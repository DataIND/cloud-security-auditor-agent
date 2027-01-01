"""The LLM client every agent uses: budget, validation, repair, circuit breaker and metrics."""

import json
import math
import threading
import time
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import structlog
from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.llm.base import (
    BudgetExceededError,
    ChatModel,
    LLMError,
    LLMOutputError,
    LLMRejectedError,
    LLMTimeoutError,
    LLMUnavailableError,
    Message,
    Reply,
    Request,
    ToolCall,
    ToolResult,
    ToolSpec,
    Usage,
    strict_schema,
)
from app.observability import LLM_CALLS, LLM_SECONDS, LLM_TOKENS, trace_generation

log = structlog.get_logger()

FAILURES_BEFORE_GIVING_UP = 3


class Budget:
    """Token and cost limit for one audit, safe to share between parallel agents.

    Each call reserves its worst case first, so parallel calls cannot overspend together. A call that would
    fit once other calls return their unused reservation waits for them.
    """

    def __init__(
        self,
        max_tokens: int,
        max_cost_usd: float,
        input_price: float,
        output_price: float,
        used: Usage | None = None,
        on_use: Callable[[Usage, float], None] | None = None,
    ) -> None:
        self._max_tokens, self._max_cost = max_tokens, max_cost_usd
        self._input_price, self._output_price = input_price, output_price
        self.used = used or Usage()
        self._reserved = Usage()
        self._on_use = on_use
        self._changed = threading.Condition()
        self.exhausted = False

    def cost(self, usage: Usage) -> float:
        total = usage.input_tokens * self._input_price + usage.output_tokens * self._output_price
        return total / 1_000_000

    @contextmanager
    def reserve(self, estimate: Usage) -> Any:
        """Yields a function that records the real usage."""
        with self._changed:
            while True:
                if not self._fits(_add(self.used, estimate)):
                    self.exhausted = True
                    self._changed.notify_all()
                    raise BudgetExceededError("The audit has used its LLM budget")
                if self._fits(_add(_add(self.used, self._reserved), estimate)):
                    break
                self._changed.wait()
            self._reserved = _add(self._reserved, estimate)
        try:
            yield self._record
        finally:
            with self._changed:
                self._reserved = _add(self._reserved, estimate, sign=-1)
                self._changed.notify_all()

    def _fits(self, usage: Usage) -> bool:
        return (
            usage.input_tokens + usage.output_tokens <= self._max_tokens
            and self.cost(usage) <= self._max_cost
        )

    def _record(self, usage: Usage) -> None:
        with self._changed:
            self.used = _add(self.used, usage)
        if self._on_use:
            self._on_use(usage, self.cost(usage))


def _add(a: Usage, b: Usage, sign: int = 1) -> Usage:
    return Usage(a.input_tokens + sign * b.input_tokens, a.output_tokens + sign * b.output_tokens)


@dataclass(frozen=True)
class ToolRun:
    call: ToolCall
    result: Any
    is_error: bool


class LLMClient:
    def __init__(self, model: ChatModel | None, budget: Budget, settings: Settings) -> None:
        self._model = model
        self.budget = budget
        self._max_tokens = settings.llm_max_output_tokens
        self._slots = threading.Semaphore(settings.llm_concurrency)
        self._failures = 0
        self._rejections: Counter[str] = Counter()
        self.calls = 0
        self.repeated_tool_calls = 0

    @property
    def available(self) -> bool:
        """False without a model, after repeated failures, or once the budget is gone."""
        return (
            self._model is not None
            and self._failures < FAILURES_BEFORE_GIVING_UP
            and not self.budget.exhausted
        )

    def structured[T: BaseModel](
        self, task: str, system: str, prompt: str, schema: type[T], json_schema: dict[str, Any] | None = None
    ) -> T:
        """Ask for an answer in a fixed shape. An invalid answer gets one chance to be corrected."""
        messages = [Message("user", f"{prompt}\n\n{_describe_shape(schema)}")]
        request = Request(
            system=system,
            messages=messages,
            max_tokens=self._max_tokens,
            schema=json_schema or strict_schema(schema),
            schema_name=schema.__name__,
        )
        for attempt in range(2):
            try:
                reply = self._call(task, request)
                return schema.model_validate_json(_json_part(reply.text))
            except ValidationError as exc:
                LLM_CALLS.labels(task, "invalid_output").inc()
                if attempt:
                    raise LLMOutputError(f"{task}: the answer does not match the schema") from exc
                problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:5])
                messages.append(Message("assistant", reply.text or "(empty)", native=reply.native))
                messages.append(
                    Message("user", f"That answer is invalid: {problems}. Send only corrected JSON.")
                )
        raise AssertionError("unreachable")

    def use_tools(
        self,
        task: str,
        system: str,
        prompt: str,
        tools: list[ToolSpec],
        run: Callable[[ToolCall], Any],
        max_calls: int,
    ) -> list[ToolRun]:
        """Let the model choose tools until it stops or reaches the limit. Returns what the tools said.

        A repeated call is answered without running it again, which stops small models from looping.
        """
        messages = [Message("user", prompt)]
        runs: list[ToolRun] = []
        seen: set[str] = set()
        while len(runs) < max_calls:
            reply = self._call(task, Request(system, messages, self._max_tokens, tools=tools))
            if not reply.tool_calls:
                break
            results, progressed = [], False
            for call in reply.tool_calls:
                key = f"{call.name}:{json.dumps(call.arguments, sort_keys=True)}"
                if key in seen:
                    self.repeated_tool_calls += 1
                    content, is_error = "You already made this call. Use the earlier result.", True
                elif len(runs) >= max_calls:
                    content, is_error = "Tool limit reached.", True
                else:
                    seen.add(key)
                    progressed = True
                    try:
                        outcome, is_error = run(call), False
                    except Exception as exc:
                        outcome, is_error = f"{type(exc).__name__}: {exc}"[:200], True
                    runs.append(ToolRun(call, outcome, is_error))
                    content = json.dumps(outcome, default=str)[:4000]
                results.append(ToolResult(call.id, call.name, content, is_error))
            messages.append(Message("assistant", reply.text, reply.tool_calls, native=reply.native))
            messages.append(Message("tool", tool_results=tuple(results)))
            if not progressed:
                break
        return runs

    def _call(self, task: str, request: Request) -> Reply:
        if self._model is None:
            raise LLMUnavailableError("No LLM is configured")
        if self._failures >= FAILURES_BEFORE_GIVING_UP:
            raise LLMUnavailableError("The LLM failed repeatedly and is skipped for this audit")
        if self._rejections[task] >= FAILURES_BEFORE_GIVING_UP:
            raise LLMRejectedError(f"The model does not support the task {task!r}")
        prompt_size = len(request.system) + sum(
            len(m.text) + sum(len(r.content) for r in m.tool_results) for m in request.messages
        )
        # About three characters per token is a cautious estimate for English and JSON.
        estimate = Usage(math.ceil(prompt_size / 3) + 200, request.max_tokens + self._model.output_headroom)
        with self._slots, self.budget.reserve(estimate) as record:
            started = time.perf_counter()
            outcome = "ok"
            reply: Reply | None = None
            try:
                reply = self._model.complete(request)
                self._failures = self._rejections[task] = 0
                return reply
            except LLMUnavailableError as exc:
                self._failures += 1
                outcome = "unavailable"
                log.warning("llm_unavailable", task=task, error=str(exc))
                if isinstance(exc, LLMTimeoutError):
                    record(estimate)
                raise
            except LLMRejectedError as exc:
                self._rejections[task] += 1
                outcome = "rejected"
                log.warning("llm_rejected", task=task, error=str(exc))
                raise
            except LLMError as exc:
                outcome = type(exc).__name__
                log.warning("llm_error", task=task, error=str(exc))
                # The provider still charged for this answer, so assume everything allowed was used.
                record(estimate)
                raise
            finally:
                seconds = time.perf_counter() - started
                self.calls += 1
                LLM_CALLS.labels(task, outcome).inc()
                LLM_SECONDS.labels(task).observe(seconds)
                if reply:
                    record(reply.usage)
                    LLM_TOKENS.labels("input").inc(reply.usage.input_tokens)
                    LLM_TOKENS.labels("output").inc(reply.usage.output_tokens)
                    trace_generation(task, self._model.name, request, reply, seconds)


def _describe_shape(schema: type[BaseModel]) -> str:
    """State the JSON shape in the prompt too.

    Providers enforce the schema, but a small model that is not told to write JSON can get stuck writing
    nothing but spaces, which the schema allows.
    """
    fields = ", ".join(
        f'"{name}": <{info.description or "value"}>' for name, info in schema.model_fields.items()
    )
    return f"Answer only with JSON in this shape: {{{fields}}}"


def _json_part(text: str) -> str:
    """Drop code fences that some models put around JSON."""
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if start != -1 and end > start else text


def build_client(
    settings: Settings,
    model: ChatModel | None,
    used: Usage | None = None,
    on_use: Callable[[Usage, float], None] | None = None,
    max_tokens: int | None = None,
) -> LLMClient:
    budget = Budget(
        settings.audit_max_tokens if max_tokens is None else max_tokens,
        settings.audit_max_cost_usd,
        settings.llm_input_price_per_mtok,
        settings.llm_output_price_per_mtok,
        used,
        on_use,
    )
    return LLMClient(model, budget, settings)

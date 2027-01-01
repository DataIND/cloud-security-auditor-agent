"""Adapters for Ollama, OpenAI, OpenAI-compatible servers, and Claude."""

import json
import re
import time
from typing import Any

import anthropic
import httpx
import ollama
import openai

from app.config import Settings
from app.llm.base import (
    ChatModel,
    LLMOutputError,
    LLMRefusedError,
    LLMRejectedError,
    LLMTimeoutError,
    LLMUnavailableError,
    Message,
    Reply,
    Request,
    ToolCall,
    Usage,
)

MAX_RETRIES = 2


def build_model(settings: Settings) -> ChatModel | None:
    """The configured model, or None when the deployment runs without an LLM."""
    match settings.llm_provider:
        case "none":
            return None
        case "ollama":
            return OllamaModel(settings)
        case "anthropic":
            return ClaudeModel(settings)
        case _:
            return OpenAIModel(settings)


def _status_error(provider: str, status: int, detail: str) -> Exception:
    """Separate "this request is not accepted" from "the provider does not work at all"."""
    error = LLMRejectedError if status in {400, 413, 422} else LLMUnavailableError
    return error(f"{provider} answered {status}: {detail[:200]}")


def _parse_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw or "{}")
        except json.JSONDecodeError as exc:
            raise LLMOutputError("Tool arguments are not valid JSON") from exc
    if not isinstance(raw, dict):
        raise LLMOutputError("Tool arguments are not an object")
    return raw


def _without_thinking(text: str) -> str:
    """Some local models print their reasoning in the answer."""
    return re.sub(r"<think>.*?(</think>|\Z)", "", text, flags=re.S).strip()


class OllamaModel:
    """Local models such as Qwen. The JSON schema is enforced by Ollama while it generates."""

    output_headroom = 0

    def __init__(self, settings: Settings, client: ollama.Client | None = None) -> None:
        self.name = settings.llm_model
        self._context = settings.llm_context_tokens
        self._client = client or ollama.Client(
            host=settings.llm_base_url or "http://localhost:11434", timeout=settings.llm_timeout_seconds
        )

    def complete(self, request: Request) -> Reply:
        messages: list[dict[str, Any]] = [{"role": "system", "content": request.system}]
        for message in request.messages:
            messages.extend(self._convert(message))
        # Ollama silently drops the start of a prompt that does not fit, which would remove the safety rules.
        size = sum(len(str(m.get("content", ""))) for m in messages) // 3 + request.max_tokens
        if size > self._context:
            raise LLMRejectedError(f"Prompt needs about {size} tokens, LLM_CONTEXT_TOKENS is {self._context}")
        response = self._send(
            model=self.name,
            messages=messages,
            tools=[
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.schema},
                }
                for t in request.tools
            ]
            or None,
            format=request.schema,
            think=False,
            options={
                "temperature": 0,
                "seed": 7,
                "num_ctx": self._context,
                "num_predict": request.max_tokens,
            },
            keep_alive="10m",
        )
        if response.done_reason == "length":
            raise LLMOutputError("The answer was cut off at the token limit")
        calls = tuple(
            ToolCall(f"call_{index}", call.function.name, _parse_arguments(dict(call.function.arguments)))
            for index, call in enumerate(response.message.tool_calls or [])
        )
        usage = Usage(response.prompt_eval_count or 0, response.eval_count or 0)
        return Reply(_without_thinking(response.message.content or ""), usage, calls)

    def _send(self, **kwargs: Any) -> Any:
        for attempt in range(MAX_RETRIES + 1):
            try:
                return self._client.chat(**kwargs)
            except ollama.ResponseError as exc:
                if exc.status_code < 500 or attempt == MAX_RETRIES:
                    # Ollama answers 500 when a model writes a malformed tool call.
                    status = 422 if exc.status_code == 500 and kwargs.get("tools") else exc.status_code
                    raise _status_error("Ollama", status, exc.error) from exc
            except httpx.TimeoutException as exc:
                # Retrying a slow local model only makes its queue longer.
                raise LLMTimeoutError("Ollama timed out") from exc
            except (httpx.HTTPError, ConnectionError) as exc:
                if attempt == MAX_RETRIES:
                    raise LLMUnavailableError("Ollama cannot be reached") from exc
            time.sleep(2**attempt)
        raise AssertionError("unreachable")

    @staticmethod
    def _convert(message: Message) -> list[dict[str, Any]]:
        if message.role == "tool":
            return [{"role": "tool", "tool_name": r.name, "content": r.content} for r in message.tool_results]
        converted: dict[str, Any] = {"role": message.role, "content": message.text}
        if message.tool_calls:
            converted["tool_calls"] = [
                {"function": {"name": call.name, "arguments": call.arguments}} for call in message.tool_calls
            ]
        return [converted]


class OpenAIModel:
    """OpenAI, and any server with the same API such as vLLM, llama.cpp or LM Studio."""

    def __init__(self, settings: Settings, client: openai.OpenAI | None = None) -> None:
        self.name = settings.llm_model
        self._hosted = settings.llm_provider == "openai"
        # Hosted reasoning models spend output tokens on reasoning before they answer.
        self.output_headroom = 4096 if self._hosted else 0
        key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else "not-needed"
        self._client = client or openai.OpenAI(
            api_key=key,
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout_seconds,
            max_retries=MAX_RETRIES,
        )

    def complete(self, request: Request) -> Reply:
        messages: list[dict[str, Any]] = [{"role": "system", "content": request.system}]
        for message in request.messages:
            messages.extend(self._convert(message))
        options: dict[str, Any] = {}
        if self._hosted:
            options["max_completion_tokens"] = request.max_tokens + self.output_headroom
        else:
            options |= {"max_tokens": request.max_tokens, "temperature": 0}
            options["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        if request.schema:
            options["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": request.schema_name, "strict": True, "schema": request.schema},
            }
        if request.tools:
            options["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.schema,
                        "strict": True,
                    },
                }
                for t in request.tools
            ]
        try:
            response = self._client.chat.completions.create(
                model=self.name,
                messages=messages,  # type: ignore[arg-type]
                **options,
            )
        except openai.APIStatusError as exc:
            raise _status_error(self.name, exc.status_code, type(exc).__name__) from exc
        except openai.APITimeoutError as exc:
            raise LLMTimeoutError("The provider did not answer in time") from exc
        except openai.APIConnectionError as exc:
            raise LLMUnavailableError(type(exc).__name__) from exc
        if not response.choices:
            raise LLMOutputError("The provider returned no answer")
        choice = response.choices[0]
        if getattr(choice.message, "refusal", None) or choice.finish_reason == "content_filter":
            raise LLMRefusedError("The provider declined the request")
        if choice.finish_reason == "length":
            raise LLMOutputError("The answer was cut off at the token limit")
        calls = tuple(
            ToolCall(call.id, call.function.name, _parse_arguments(call.function.arguments))
            for call in choice.message.tool_calls or []
            if call.type == "function"
        )
        usage = response.usage
        return Reply(
            _without_thinking(choice.message.content or ""),
            Usage(usage.prompt_tokens, usage.completion_tokens) if usage else Usage(),
            calls,
        )

    @staticmethod
    def _convert(message: Message) -> list[dict[str, Any]]:
        if message.role == "tool":
            return [
                {"role": "tool", "tool_call_id": r.call_id, "content": r.content}
                for r in message.tool_results
            ]
        converted: dict[str, Any] = {"role": message.role, "content": message.text}
        if message.tool_calls:
            converted["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                }
                for call in message.tool_calls
            ]
        return [converted]


class ClaudeModel:
    """Claude through the official SDK, with enforced JSON output and prompt caching."""

    # Current Claude models think before answering, and those tokens count towards the output limit.
    output_headroom = 8192
    FALLBACK_BETA = "server-side-fallback-2026-07-01"
    FALLBACK_MODELS = (
        "claude-opus-5-",
        "claude-sonnet-5-5",
        "claude-sonnet-5-6",
        "claude-fable-5-",
    )

    def __init__(self, settings: Settings, client: anthropic.Anthropic | None = None) -> None:
        self.name = settings.llm_model
        self._effort = settings.llm_effort
        # Security topics can trigger a false refusal. Claude can then retry on another model by itself.
        self._use_fallback = self.name.startswith(self.FALLBACK_MODELS) and not settings.llm_base_url
        key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else None
        self._client = client or anthropic.Anthropic(
            api_key=key,
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout_seconds,
            max_retries=MAX_RETRIES,
        )

    def complete(self, request: Request) -> Reply:
        output_config: dict[str, Any] = {}
        if self._effort != "none":
            output_config["effort"] = self._effort
        if request.schema:
            output_config["format"] = {"type": "json_schema", "schema": request.schema}
        options: dict[str, Any] = {}
        if output_config:
            options["output_config"] = output_config
        if request.tools:
            options["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.schema, "strict": True}
                for t in request.tools
            ]
        if self._use_fallback:
            options |= {"betas": [self.FALLBACK_BETA], "fallbacks": "default"}
        try:
            response = self._client.beta.messages.create(
                model=self.name,
                max_tokens=request.max_tokens + self.output_headroom,
                system=[{"type": "text", "text": request.system, "cache_control": {"type": "ephemeral"}}],
                messages=[self._convert(message) for message in request.messages],  # type: ignore[misc]
                **options,
            )
        except anthropic.APIStatusError as exc:
            raise _status_error(self.name, exc.status_code, type(exc).__name__) from exc
        except anthropic.APITimeoutError as exc:
            raise LLMTimeoutError("The provider did not answer in time") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMUnavailableError(type(exc).__name__) from exc
        if response.stop_reason == "refusal":
            raise LLMRefusedError("Claude declined the request")
        if response.stop_reason not in {"end_turn", "tool_use"}:
            raise LLMOutputError(f"Claude stopped early: {response.stop_reason}")
        texts = [block.text for block in response.content if block.type == "text"]
        calls = tuple(
            ToolCall(block.id, block.name, _parse_arguments(block.input))
            for block in response.content
            if block.type == "tool_use"
        )
        usage = response.usage
        cached = (usage.cache_read_input_tokens or 0) + (usage.cache_creation_input_tokens or 0)
        # With a JSON schema the last text block holds the answer.
        text = (texts[-1] if request.schema else "\n".join(texts)) if texts else ""
        return Reply(text, Usage(usage.input_tokens + cached, usage.output_tokens), calls, response.content)

    @staticmethod
    def _convert(message: Message) -> dict[str, Any]:
        if message.role == "tool":
            return {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": r.call_id,
                        "content": r.content,
                        "is_error": r.is_error,
                    }
                    for r in message.tool_results
                ],
            }
        return {"role": message.role, "content": message.native or message.text}

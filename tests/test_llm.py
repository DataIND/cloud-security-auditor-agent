"""Provider adapters, structured output and budgets."""

import json
import threading
from types import SimpleNamespace

import anthropic
import httpx
import ollama
import openai
import pytest
from pydantic import BaseModel, Field

from app.config import Settings
from app.llm.base import (
    BudgetExceededError,
    LLMOutputError,
    LLMRefusedError,
    LLMRejectedError,
    LLMUnavailableError,
    Message,
    Request,
    ToolCall,
    ToolResult,
    ToolSpec,
    Usage,
    strict_schema,
)
from app.llm.client import Budget, build_client
from app.llm.providers import ClaudeModel, OllamaModel, OpenAIModel, build_model
from tests.fakes import ScriptedModel


class Inner(BaseModel):
    value: int = Field(ge=1, le=5)


class Answer(BaseModel):
    title: str = Field(max_length=10)
    items: list[Inner] = []


REQUEST = Request("rules", [Message("user", "hi")], 200, schema=strict_schema(Answer), schema_name="Answer")
TOOL = ToolSpec(
    "look", "Look", {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
)


def test_strict_schema_is_portable():
    schema = strict_schema(Answer)
    assert schema["required"] == ["title", "items"]
    assert "title" in schema["properties"], "a field called title must survive"
    inner = schema["properties"]["items"]["items"]
    assert inner == {
        "type": "object",
        "properties": {"value": {"type": "integer"}},
        "required": ["value"],
        "additionalProperties": False,
    }


# --- Structured output ---


def test_invalid_answer_is_repaired_once(settings):
    replies = iter(
        ['{"title": "much too long title", "items": []}', '```json\n{"title": "ok", "items": []}\n```']
    )
    model = ScriptedModel(Answer=lambda request: next(replies))
    assert build_client(settings, model).structured("t", "s", "p", Answer).title == "ok"
    assert "title" in model.requests[1].messages[-1].text


def test_second_invalid_answer_is_an_error(settings):
    with pytest.raises(LLMOutputError):
        build_client(settings, ScriptedModel(Answer="not json")).structured("t", "s", "p", Answer)


# --- Budget ---


def test_parallel_calls_cannot_overspend():
    budget = Budget(1000, 10, 0, 0)
    gate = threading.Barrier(4)
    outcomes = []

    def spend():
        gate.wait()
        try:
            with budget.reserve(Usage(300, 100)) as record:
                record(Usage(300, 100))
            outcomes.append("ok")
        except BudgetExceededError:
            outcomes.append("stopped")

    threads = [threading.Thread(target=spend) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(outcomes) == ["ok", "ok", "stopped", "stopped"]
    assert budget.used == Usage(600, 200)


def test_cost_limit():
    budget = Budget(10**9, 0.01, input_price=5, output_price=25)
    with pytest.raises(BudgetExceededError), budget.reserve(Usage(1000, 1000)):
        pass


def test_call_waits_for_reservations_instead_of_giving_up():
    budget = Budget(1000, 1, 0, 0)
    holding, outcome = threading.Event(), []

    def wait_for_room():
        holding.wait(5)
        with budget.reserve(Usage(0, 900)) as record:
            record(Usage(0, 10))
            outcome.append("ok")

    thread = threading.Thread(target=wait_for_room)
    thread.start()
    with budget.reserve(Usage(0, 900)) as record:
        holding.set()
        thread.join(0.1)
        assert outcome == []
        record(Usage(0, 10))
    thread.join(5)
    assert outcome == ["ok"] and not budget.exhausted


def test_cut_off_answer_costs_the_whole_allowance(settings):
    model = ScriptedModel(Answer=LLMOutputError("cut off"))
    model.output_headroom = 8192
    client = build_client(settings, model)
    with pytest.raises(LLMOutputError):
        client.structured("t", "s", "p", Answer)
    assert client.budget.used.output_tokens == settings.llm_max_output_tokens + 8192


def test_unused_reservation_is_returned():
    budget = Budget(1000, 1, 0, 0)
    for _ in range(5):
        with budget.reserve(Usage(0, 900)) as record:
            record(Usage(0, 10))
    assert budget.used == Usage(0, 50)


# --- Ollama ---


def ollama_model(handler, **overrides) -> OllamaModel:
    client = ollama.Client("http://ollama.test")
    client._client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://ollama.test")
    return OllamaModel(Settings(_env_file=None, llm_provider="ollama", **overrides), client)


def test_ollama_request_and_reply():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        message = {"role": "assistant", "content": "<think>hmm</think>{}"}
        return httpx.Response(
            200, json={"message": message, "done_reason": "stop", "prompt_eval_count": 7, "eval_count": 3}
        )

    reply = ollama_model(handler).complete(REQUEST)
    assert reply.text == "{}"
    assert reply.usage == Usage(7, 3)
    assert seen["think"] is False
    assert seen["format"]["required"] == ["title", "items"]
    assert seen["options"]["num_ctx"] == 8192


def test_ollama_refuses_a_prompt_that_would_be_truncated():
    model = ollama_model(lambda request: pytest.fail("must not be sent"), llm_context_tokens=2048)
    with pytest.raises(LLMRejectedError, match="LLM_CONTEXT_TOKENS"):
        model.complete(Request("s", [Message("user", "x" * 9000)], 200))


def test_ollama_errors(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    missing = ollama_model(lambda request: httpx.Response(404, json={"error": "model not found"}))
    with pytest.raises(LLMUnavailableError, match="not found"):
        missing.complete(REQUEST)
    attempts = []

    def refuse(request):
        attempts.append(1)
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMUnavailableError):
        ollama_model(refuse).complete(REQUEST)
    assert len(attempts) == 3


# --- OpenAI ---


def openai_model(handler, provider="openai") -> OpenAIModel:
    settings = Settings(
        _env_file=None,
        llm_provider=provider,
        llm_model="m",
        llm_api_key="k",
        llm_base_url="http://openai.test/v1",
    )
    client = openai.OpenAI(api_key="k", base_url="http://openai.test/v1", max_retries=0)
    client.chat.completions.create = handler
    return OpenAIModel(settings, client)


def completion(content=None, finish="stop", calls=None, refusal=None):
    message = SimpleNamespace(content=content, tool_calls=calls, refusal=refusal)
    usage = SimpleNamespace(prompt_tokens=5, completion_tokens=2)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)], usage=usage)


def test_openai_hosted_and_compatible_parameters():
    seen = {}

    def handler(**kwargs):
        seen.clear()
        seen.update(kwargs)
        return completion("{}")

    openai_model(handler).complete(REQUEST)
    assert seen["response_format"]["json_schema"]["strict"] is True
    assert "temperature" not in seen and seen["max_completion_tokens"] > 200
    openai_model(handler, "openai_compatible").complete(REQUEST)
    assert seen["max_tokens"] == 200


def test_openai_tool_round_trip():
    call = SimpleNamespace(
        id="c1", type="function", function=SimpleNamespace(name="look", arguments='{"a": 1}')
    )
    seen = {}

    def handler(**kwargs):
        seen.update(kwargs)
        return completion(None, "tool_calls", [call])

    history = [
        Message("user", "hi"),
        Message("assistant", "", (ToolCall("c0", "look", {}),)),
        Message("tool", tool_results=(ToolResult("c0", "look", "data"),)),
    ]
    reply = openai_model(handler).complete(Request("s", history, 100, tools=[TOOL]))
    assert reply.tool_calls == (ToolCall("c1", "look", {"a": 1}),)
    assert seen["messages"][-1] == {"role": "tool", "tool_call_id": "c0", "content": "data"}


@pytest.mark.parametrize(
    ("answer", "error"),
    [
        (completion("x", "length"), LLMOutputError),
        (completion(None, refusal="no"), LLMRefusedError),
        (completion("x", "content_filter"), LLMRefusedError),
    ],
)
def test_openai_bad_endings(answer, error):
    with pytest.raises(error):
        openai_model(lambda **kwargs: answer).complete(REQUEST)


# --- Claude ---


def claude_model(handler, model="claude-opus-5-6") -> ClaudeModel:
    settings = Settings(_env_file=None, llm_provider="anthropic", llm_model=model, llm_api_key="k")
    client = anthropic.Anthropic(api_key="k", max_retries=0)
    client.beta.messages.create = handler
    return ClaudeModel(settings, client)


def claude_reply(stop="end_turn", *blocks):
    usage = SimpleNamespace(
        input_tokens=5, output_tokens=2, cache_read_input_tokens=10, cache_creation_input_tokens=None
    )
    return SimpleNamespace(stop_reason=stop, content=list(blocks), usage=usage)


def block(kind, **fields):
    return SimpleNamespace(type=kind, **fields)


def test_claude_request_uses_current_parameters():
    seen = {}

    def handler(**kwargs):
        seen.update(kwargs)
        return claude_reply("end_turn", block("thinking", thinking=""), block("text", text="{}"))

    reply = claude_model(handler).complete(REQUEST)
    assert reply.text == "{}"
    assert reply.usage == Usage(15, 2)
    assert seen["output_config"]["format"]["type"] == "json_schema"
    assert seen["fallbacks"] == "default"
    assert not {"temperature", "thinking", "tool_choice"} & set(seen)


def test_claude_gets_its_own_blocks_back_unchanged():
    blocks = [
        block("thinking", thinking="", signature="sig"),
        block("tool_use", id="t1", name="look", input={}),
    ]
    seen = []

    def handler(**kwargs):
        seen.append(kwargs)
        return claude_reply("tool_use", *blocks)

    model = claude_model(handler)
    reply = model.complete(Request("s", [Message("user", "hi")], 100, tools=[TOOL]))
    history = [
        Message("user", "hi"),
        Message("assistant", reply.text, reply.tool_calls, native=reply.native),
        Message("tool", tool_results=(ToolResult("t1", "look", "data"),)),
    ]
    model.complete(Request("s", history, 100, tools=[TOOL]))
    assert seen[1]["messages"][1]["content"] == blocks
    assert seen[1]["messages"][2]["content"][0]["tool_use_id"] == "t1"


@pytest.mark.parametrize(
    ("stop", "error"),
    [
        ("refusal", LLMRefusedError),
        ("max_tokens", LLMOutputError),
        ("schema_enforcement_failed", LLMOutputError),
    ],
)
def test_claude_bad_endings(stop, error):
    with pytest.raises(error):
        claude_model(lambda **kwargs: claude_reply(stop, block("text", text="{"))).complete(REQUEST)


def test_provider_selection():
    assert build_model(Settings(_env_file=None, llm_provider="none")) is None
    assert isinstance(build_model(Settings(_env_file=None, llm_provider="ollama")), OllamaModel)
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        Settings(_env_file=None, llm_provider="anthropic")


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (400, LLMRejectedError),
        (401, LLMUnavailableError),
        (404, LLMUnavailableError),
        (529, LLMUnavailableError),
    ],
)
def test_rejected_requests_are_not_confused_with_an_outage(status, error):
    def refuse(**kwargs):
        response = httpx.Response(status, request=httpx.Request("POST", "http://llm.test"))
        raise openai.APIStatusError("x", response=response, body=None)

    with pytest.raises(error):
        openai_model(refuse).complete(REQUEST)


@pytest.mark.parametrize(
    ("status", "tools", "error"),
    [(400, [TOOL], LLMRejectedError), (500, [TOOL], LLMRejectedError), (500, [], LLMUnavailableError)],
)
def test_ollama_error_kinds(status, tools, error, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    model = ollama_model(lambda request: httpx.Response(status, json={"error": "no tools"}))
    with pytest.raises(error) as caught:
        model.complete(Request("s", [Message("user", "x")], 200, tools=tools))
    assert type(caught.value) is error

"""Provider-neutral model interface.

The rest of the application only uses these types, so changing from a local Qwen model to OpenAI or Claude
is a configuration change.
"""

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from pydantic import BaseModel


class LLMError(Exception):
    """Base class. Callers catch it and fall back to text written by code."""


class LLMUnavailableError(LLMError):
    """The provider cannot be reached or used at all. Repeated failures stop all further calls."""


class LLMTimeoutError(LLMUnavailableError):
    """No answer in time. A hosted provider may still charge for the work."""


class LLMRejectedError(LLMError):
    """The provider does not accept this kind of request, for example tools on a model without tool support.

    Other kinds of requests may still work, so this only stops the task it happened in.
    """


class LLMOutputError(LLMError):
    """The model answered, but not in a usable form."""


class LLMRefusedError(LLMError):
    """The provider's safety system declined the request."""


class BudgetExceededError(LLMError):
    """The audit has used its token or cost allowance."""


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    name: str
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    schema: dict[str, Any]


@dataclass(frozen=True)
class Message:
    role: Literal["user", "assistant", "tool"]
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_results: tuple[ToolResult, ...] = ()
    native: Any = None
    """The provider's own message object, sent back unchanged. Claude needs its thinking blocks returned."""


@dataclass(frozen=True)
class Reply:
    text: str
    usage: Usage
    tool_calls: tuple[ToolCall, ...] = ()
    native: Any = None


@dataclass
class Request:
    system: str
    messages: list[Message]
    max_tokens: int
    schema: dict[str, Any] | None = None
    schema_name: str = "answer"
    tools: list[ToolSpec] = field(default_factory=list)


class ChatModel(Protocol):
    name: str
    output_headroom: int
    """Extra output tokens the provider may use for reasoning, counted when reserving budget."""

    def complete(self, request: Request) -> Reply: ...


UNSUPPORTED_KEYWORDS = {
    "title",
    "default",
    "minLength",
    "maxLength",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minItems",
    "maxItems",
    "pattern",
}


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON schema in the subset every provider can enforce.

    Limits such as maximum lengths are removed here and still checked by Pydantic afterwards.
    """
    schema = model.model_json_schema()
    definitions = schema.pop("$defs", {})

    def convert(node: Any, is_property_map: bool = False) -> Any:
        if isinstance(node, list):
            return [convert(item) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            return convert(definitions[node["$ref"].rsplit("/", 1)[-1]])
        if is_property_map:
            return {name: convert(value) for name, value in node.items()}
        result = {
            key: convert(value, is_property_map=key == "properties")
            for key, value in node.items()
            if key not in UNSUPPORTED_KEYWORDS
        }
        if result.get("type") == "object":
            result["additionalProperties"] = False
            result["required"] = list(result.get("properties", {}))
        return result

    return convert(schema)

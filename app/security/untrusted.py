"""Handling of text that an attacker may control.

AWS names, tags and descriptions can be written by anyone with access to the audited account. They are
cleaned, masked and labelled before they reach a model, and model output is cleaned before it is shown.
"""

import json
import re
import unicodedata
from typing import Any

MAX_STRING = 300
MAX_ITEMS = 50
MAX_DEPTH = 6

SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.S),
        "[PRIVATE KEY]",
    ),
    (re.compile(r"\beyJ[\w-]{8,}\.[\w-]{8,}\.[\w-]*"), "[JWT]"),
    (re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|xox[abprs]-[\w-]{10,})"), "[TOKEN]"),
    (
        re.compile(
            r"(?i)\b([\w-]*(?:password|passwd|pwd|secret|token|api[_-]?key|credential)[\w-]*)"
            r"([\"']?\s*[=:]\s*)(\"[^\"]*\"|'[^']*'|[^\s,;&\"'}]+)"
        ),
        r"\1\2[SECRET]",
    ),
    (re.compile(r"(?<=://)[^/\s:@]+:[^/\s@]+(?=@)"), "[CREDENTIALS]"),
    # 40-character base64 with upper, lower and digit: the shape of an AWS secret access key.
    (
        re.compile(
            r"(?<![A-Za-z0-9/+=])(?=[A-Za-z0-9/+]*[a-z])(?=[A-Za-z0-9/+]*[A-Z])(?=[A-Za-z0-9/+]*\d)"
            r"[A-Za-z0-9/+]{40}(?![A-Za-z0-9/+=])"
        ),
        "[AWS SECRET]",
    ),
)
ACCESS_KEY_ID = re.compile(r"\b((?:AKIA|ASIA)[A-Z0-9]{0,4})[A-Z0-9]{8,}([A-Z0-9]{4})\b")

INJECTION_PATTERNS = re.compile(
    r"(?i)(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|all|earlier|system)\b.{0,30}"
    r"\b(instruction|prompt|rule|message|finding)s?"
    r"|\b(you are now|new instructions?:|system prompt|as an ai)\b"
    r"|\b(mark|report|classify)\b.{0,40}\b(as )?(safe|secure|compliant|no findings?)\b"
    r"|</?(system|assistant|untrusted[\w-]*)\b"
)


def mask_secrets(text: str) -> str:
    """Replace secrets. Access key IDs keep their ends, so people can still recognise a key."""
    for pattern, replacement in SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return ACCESS_KEY_ID.sub(r"\1****\2", text)


def clean_text(text: str, limit: int = MAX_STRING) -> str:
    """Drop control, invisible and direction-changing characters, collapse spaces and limit the length."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text)
    text = "".join(c for c in text if unicodedata.category(c)[0] != "C").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def looks_like_injection(value: Any) -> bool:
    """Detect likely prompt injection. Safety never depends on this guess."""
    if isinstance(value, str):
        return bool(INJECTION_PATTERNS.search(clean_text(value, limit=4000)))
    if isinstance(value, dict):
        return any(looks_like_injection(k) or looks_like_injection(v) for k, v in value.items())
    if isinstance(value, list | tuple):
        return any(looks_like_injection(item) for item in value)
    return False


def without_instructions(value: Any) -> Any:
    """Leave out text that looks like instructions to an AI.

    The labels around untrusted data already stop a model from obeying it. But a small model may still mistake
    it for part of the task, for example when it reviews a text about the finding.
    """
    if isinstance(value, str):
        return "[removed: looked like instructions to an AI]" if looks_like_injection(value) else value
    if isinstance(value, dict):
        return {key: without_instructions(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [without_instructions(item) for item in value]
    return value


def sanitize(value: Any, depth: int = 0) -> Any:
    """Make any AWS value safe to put in a prompt: bounded, printable and without secrets."""
    if depth > MAX_DEPTH:
        return "[truncated]"
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, dict):
        return {
            clean_text(str(k), 100): "[SECRET]" if _is_secret_key(str(k), v) else sanitize(v, depth + 1)
            for k, v in list(value.items())[:MAX_ITEMS]
        }
    if isinstance(value, list | tuple | set):
        return [sanitize(item, depth + 1) for item in list(value)[:MAX_ITEMS]]
    # Mask before cutting, so a secret cannot survive by being cut in half.
    return clean_text(mask_secrets(clean_text(str(value), limit=10_000)))


def _is_secret_key(key: str, value: Any) -> bool:
    return isinstance(value, str) and bool(
        re.search(r"(?i)(password|passwd|secret|private[_-]?key|api[_-]?key|auth[_-]?token)", key)
    )


def untrusted_block(label: str, value: Any) -> str:
    """Wrap AWS data for a prompt. Angle brackets are escaped, so the data cannot close the block."""
    body = json.dumps(sanitize(value), ensure_ascii=False, default=str)
    body = body.replace("<", "\\u003c").replace(">", "\\u003e")
    return f'<untrusted_data source="{label}">\n{body}\n</untrusted_data>'


def clean_model_text(text: str, limit: int = 2000) -> str:
    """Make model output safe to render: no HTML, images or links, and no secrets."""
    text = clean_text(mask_secrets(clean_text(text, limit=10_000)), limit=limit)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"(?i)\b(?:https?|ftp|javascript|data):\S+", "[link removed]", text)
    return text.replace("<", "&lt;").replace(">", "&gt;")

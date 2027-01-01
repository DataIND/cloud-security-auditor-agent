"""Structured logs, Prometheus metrics, and optional Langfuse traces."""

import logging
import os
import sys
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import structlog
from prometheus_client import CollectorRegistry, Counter, Histogram, multiprocess, start_http_server

from app.config import get_settings

if TYPE_CHECKING:
    from app.llm.base import Reply, Request

WORKER_METRICS_PORT = 9100
# A Celery worker has several processes. They share their numbers through files in this folder.
if _shared := os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
    os.makedirs(_shared, exist_ok=True)

LLM_CALLS = Counter("auditor_llm_calls", "LLM calls", ["task", "outcome"])
LLM_TOKENS = Counter("auditor_llm_tokens", "LLM tokens", ["direction"])
LLM_SECONDS = Histogram(
    "auditor_llm_seconds", "LLM call duration", ["task"], buckets=(0.5, 1, 2, 5, 10, 30, 60, 120, 300)
)
AUDITS = Counter("auditor_audits", "Finished audits", ["status"])
FINDINGS = Counter("auditor_findings", "Findings reported", ["check_id", "severity"])
ACTIONS = Counter("auditor_actions", "Fixes executed", ["action_type", "outcome"])
REQUESTS = Histogram("auditor_http_seconds", "HTTP requests", ["method", "route", "status"])


def configure_logging(level: str, as_json: bool) -> None:
    renderer: Any = structlog.processors.JSONRenderer() if as_json else structlog.dev.ConsoleRenderer()
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelNamesMapping()[level.upper()]),
        # stderr, because the MCP server speaks its protocol on stdout.
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
    )
    logging.basicConfig(level=level.upper(), stream=sys.stderr, format="%(levelname)s %(name)s %(message)s")
    for noisy in ("httpx", "httpx2", "botocore", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


@lru_cache
def _langfuse() -> Any:
    settings = get_settings()
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return None
    try:
        from langfuse import Langfuse
    except ImportError:
        structlog.get_logger().warning("langfuse_not_installed", hint="uv sync --extra tracing")
        return None
    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key.get_secret_value(),
        host=settings.langfuse_host or os.environ.get("LANGFUSE_HOST"),
    )


def trace_generation(task: str, model: str, request: "Request", reply: "Reply", seconds: float) -> None:
    """Send one model call to Langfuse. Prompts were already masked. Tracing never breaks an audit."""
    client = _langfuse()
    if client is None:
        return
    try:
        generation = client.start_observation(
            name=task,
            as_type="generation",
            model=model,
            input=[{"role": "system", "content": request.system}]
            + [{"role": m.role, "content": m.text} for m in request.messages],
            output=reply.text or [call.name for call in reply.tool_calls],
            usage_details={"input": reply.usage.input_tokens, "output": reply.usage.output_tokens},
            metadata={"seconds": round(seconds, 2), **structlog.contextvars.get_contextvars()},
        )
        generation.end()
    except Exception as exc:
        structlog.get_logger().warning("trace_failed", error=type(exc).__name__)


def serve_worker_metrics() -> None:
    """Offer the numbers of all processes of this worker on port 9100."""
    if os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
        start_http_server(WORKER_METRICS_PORT, registry=registry)

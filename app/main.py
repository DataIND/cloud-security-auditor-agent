"""FastAPI application."""

import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import text

from app.api.routes import router
from app.config import get_settings
from app.db.session import get_engine
from app.observability import REQUESTS, configure_logging
from app.rag.search import get_search
from app.security.limits import RateLimitedError, redis_client
from app.services.audits import ConflictError

log = structlog.get_logger()
MAX_BODY_BYTES = 256 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    log.info(
        "api_started", environment=settings.environment, llm=settings.llm_provider, model=settings.llm_model
    )
    if settings.llm_provider != "none":
        # The first start downloads the search models. Without this, the first chat request would wait.
        threading.Thread(target=get_search, args=(settings,), daemon=True).start()
    yield
    get_engine().dispose()


app = FastAPI(
    title="Cloud Security Auditor Agent",
    description="Audits AWS accounts and applies fixes only after human approval.",
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(router)


@app.middleware("http")
async def observe(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    """Request ID, access log, metrics, and a limit on the body size."""
    request_id = str(uuid.uuid4())
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=request_id)
    started = time.perf_counter()
    size = request.headers.get("content-length", "0")
    response: Response
    if "transfer-encoding" in request.headers or not size.isdigit() or int(size) > MAX_BODY_BYTES:
        response = JSONResponse({"detail": "Request body is too large or has no length"}, 413)
    else:
        try:
            response = await call_next(request)
        except Exception:
            log.exception("request_failed", method=request.method, path=request.url.path)
            response = JSONResponse({"detail": "Internal error", "request_id": request_id}, 500)
    seconds = time.perf_counter() - started
    route = getattr(request.scope.get("route"), "path", "unmatched")
    REQUESTS.labels(request.method, route, response.status_code).observe(seconds)
    if not route.startswith(("/health", "/metrics")):
        log.info(
            "request",
            method=request.method,
            route=route,
            status=response.status_code,
            ms=round(seconds * 1000),
        )
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.exception_handler(ConflictError)
async def conflict(request: Request, exc: ConflictError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, 409)


@app.exception_handler(RateLimitedError)
async def rate_limited(request: Request, exc: RateLimitedError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, 429, {"Retry-After": str(exc.retry_after)})


@app.get("/health/live", tags=["health"])
def live() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/ready", tags=["health"])
def ready() -> JSONResponse:
    """Ready when the database answers. Redis is reported, but work continues without it."""
    checks = {"database": True, "redis": True}
    try:
        with get_engine().connect() as connection:
            connection.execute(text("SELECT 1"))
    except Exception:
        checks["database"] = False
    try:
        redis_client().ping()
    except Exception:
        checks["redis"] = False
    return JSONResponse(checks, 200 if checks["database"] else 503)


@app.get("/metrics", include_in_schema=False)
def metrics() -> PlainTextResponse:
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)

"""Request rate limits, counted in Redis so that all API instances share them."""

import time
from functools import lru_cache

import redis
import structlog

from app.config import get_settings

log = structlog.get_logger()


class RateLimitedError(Exception):
    def __init__(self, retry_after: int) -> None:
        super().__init__("Too many requests")
        self.retry_after = retry_after


@lru_cache
def redis_client() -> redis.Redis:
    return redis.Redis.from_url(get_settings().redis_url, socket_timeout=2, socket_connect_timeout=2)


def check_rate(name: str, subject: str, limit: int, window_seconds: int) -> None:
    """Allow ``limit`` requests per window. If Redis is down, requests are allowed: every audit and chat
    still has its own token and cost limit."""
    window = int(time.time()) // window_seconds
    key = f"rate:{name}:{subject}:{window}"
    try:
        pipeline = redis_client().pipeline()
        pipeline.incr(key)
        pipeline.expire(key, window_seconds)
        count = pipeline.execute()[0]
    except redis.RedisError as exc:
        log.warning("rate_limit_unavailable", error=type(exc).__name__)
        return
    if count > limit:
        raise RateLimitedError((window + 1) * window_seconds - int(time.time()))

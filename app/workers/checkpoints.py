"""LangGraph checkpoints in PostgreSQL. This is what lets an audit continue after a crash."""

from functools import lru_cache

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg import Connection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import ConnectionPool

from app.config import Settings, get_settings


def _plain_url(settings: Settings) -> str:
    return settings.database_url.replace("postgresql+psycopg://", "postgresql://", 1)


@lru_cache
def get_checkpointer() -> BaseCheckpointSaver:
    settings = get_settings()
    if settings.database_url.startswith("sqlite"):
        return InMemorySaver()
    pool: ConnectionPool[Connection[DictRow]] = ConnectionPool(
        _plain_url(settings),
        min_size=1,
        max_size=4,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        check=ConnectionPool.check_connection,
        open=True,
    )
    return PostgresSaver(pool)


def setup_checkpoints(settings: Settings) -> None:
    if not settings.database_url.startswith("sqlite"):
        with PostgresSaver.from_conn_string(_plain_url(settings)) as saver:
            saver.setup()

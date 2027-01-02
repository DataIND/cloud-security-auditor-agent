from typing import Any, Literal

from alembic import context
from sqlalchemy import text

from app.db.models import Base, UtcDateTime
from app.db.session import get_engine

MIGRATION_LOCK = 72_014_501


def render_item(kind: str, obj: Any, _: Any) -> str | Literal[False]:
    """Write the plain column type, so that old migrations never import application code."""
    return "sa.DateTime(timezone=True)" if kind == "type" and isinstance(obj, UtcDateTime) else False


def run() -> None:
    with get_engine().connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=Base.metadata,
            compare_type=True,
            render_item=render_item,
            include_name=lambda name, kind, _: kind != "table" or not (name or "").startswith("checkpoint"),
        )
        with context.begin_transaction():
            if connection.dialect.name == "postgresql":
                # Two containers starting together must not run the same migration.
                connection.execute(text(f"SELECT pg_advisory_xact_lock({MIGRATION_LOCK})"))
            context.run_migrations()


run()

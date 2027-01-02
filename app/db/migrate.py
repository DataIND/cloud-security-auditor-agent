"""Prepare the database: ``python -m app.db.migrate``. Safe to run on every deployment."""

from pathlib import Path

from alembic import command
from alembic.config import Config

from app.config import get_settings
from app.workers.checkpoints import setup_checkpoints


def main() -> None:
    settings = get_settings()
    config = Config(Path(__file__).resolve().parents[2] / "alembic.ini")
    command.upgrade(config, "head")
    setup_checkpoints(settings)
    print("Database is up to date")


if __name__ == "__main__":
    main()

from collections.abc import AsyncIterator
from pathlib import Path

import pytest_asyncio
from alembic.config import Config
from alembic.operations import Operations
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from pydantic import SecretStr
from sqlalchemy import Connection

from arena.config.settings import DatabaseSettings
from arena.database.database import Database

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
IN_MEMORY_CONNECTION_STRING = "sqlite+aiosqlite:///:memory:"


def _list_migrations() -> list[object]:
    """Every migration module, oldest first."""
    alembic_config = Config(str(REPOSITORY_ROOT / "alembic.ini"))
    alembic_config.set_main_option("script_location", str(REPOSITORY_ROOT / "alembic"))
    script_directory = ScriptDirectory.from_config(alembic_config)
    return [
        script.module
        for script in reversed(list(script_directory.walk_revisions("base", "heads")))
    ]


def upgrade_to_head(connection: Connection) -> None:
    """Run every migration's upgrade() on a connection, as `make migrate` does."""
    with Operations.context(MigrationContext.configure(connection)):
        for migration in _list_migrations():
            migration.upgrade()  # type: ignore[attr-defined]


def downgrade_to_base(connection: Connection) -> None:
    """Run every migration's downgrade(), newest first."""
    with Operations.context(MigrationContext.configure(connection)):
        for migration in reversed(_list_migrations()):
            migration.downgrade()  # type: ignore[attr-defined]


@pytest_asyncio.fixture
async def migrated_database() -> AsyncIterator[Database]:
    """An in-memory database with every migration applied; gone after the test."""
    database = Database(
        DatabaseSettings(connection_string=SecretStr(IN_MEMORY_CONNECTION_STRING))
    )
    async with database.transactional_scope() as db_session:
        connection = await db_session.connection()
        await connection.run_sync(upgrade_to_head)
    yield database
    await database.close()

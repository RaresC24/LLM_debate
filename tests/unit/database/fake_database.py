from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

from sqlalchemy.ext.asyncio import AsyncSession

from arena.database.database import Database


def build_db_session_mock() -> AsyncMock:
    """Build a session whose `execute` result can be configured synchronously."""
    db_session_mock = AsyncMock(spec=AsyncSession)
    db_session_mock.execute.return_value = MagicMock()
    return db_session_mock


def build_database_mock(db_session_mock: AsyncMock | None = None) -> MagicMock:
    """Build a `Database` whose every transaction yields the same session mock."""
    db_session = db_session_mock or build_db_session_mock()

    @asynccontextmanager
    async def transactional_scope() -> AsyncIterator[AsyncMock]:
        yield db_session

    database_mock = MagicMock(spec=Database)
    database_mock.transactional_scope.side_effect = transactional_scope
    return database_mock

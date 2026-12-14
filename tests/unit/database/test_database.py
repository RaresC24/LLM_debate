from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from pydantic import SecretStr
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from arena.config.settings import DatabaseSettings
from arena.database.database import Database
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException

# In-memory SQLite: no file and no server, gone when the engine closes.
IN_MEMORY_CONNECTION_STRING = "sqlite+aiosqlite:///:memory:"


def build_database_settings(connection_string: str) -> DatabaseSettings:
    return DatabaseSettings(connection_string=SecretStr(connection_string))


class TestDatabase:
    @pytest_asyncio.fixture
    async def database(self) -> AsyncIterator[Database]:
        database = Database(build_database_settings(IN_MEMORY_CONNECTION_STRING))
        yield database
        await database.close()

    @pytest.mark.asyncio
    async def test_transactional_scope_commits_when_block_ends(
        self, database: Database
    ) -> None:
        with patch.object(
            AsyncSession, "commit", new_callable=AsyncMock
        ) as commit_mock:
            async with database.transactional_scope():
                pass

        commit_mock.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_transactional_scope_does_not_commit_when_block_raises(
        self, database: Database
    ) -> None:
        with (
            patch.object(AsyncSession, "commit", new_callable=AsyncMock) as commit_mock,
            pytest.raises(AppException) as error,
        ):
            async with database.transactional_scope():
                raise AppException(AppErrorCode.DATABASE_QUERY_FAILED)

        assert error.value.error_code == AppErrorCode.DATABASE_QUERY_FAILED
        commit_mock.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_transactional_scope_raises_database_query_failed_when_commit_fails(
        self, database: Database
    ) -> None:
        with (
            patch.object(
                AsyncSession,
                "commit",
                new_callable=AsyncMock,
                side_effect=SQLAlchemyError("commit failed"),
            ),
            pytest.raises(AppException) as error,
        ):
            async with database.transactional_scope():
                pass

        assert error.value.error_code == AppErrorCode.DATABASE_QUERY_FAILED

    @pytest.mark.asyncio
    async def test_connections_check_foreign_keys(self, database: Database) -> None:
        async with database.transactional_scope() as db_session:
            foreign_keys = await db_session.execute(text("PRAGMA foreign_keys"))

            assert foreign_keys.scalar_one() == 1

    @pytest.mark.asyncio
    async def test_check_connection_passes_when_database_answers(
        self, database: Database
    ) -> None:
        await database.check_connection()

    @pytest.mark.asyncio
    async def test_check_connection_raises_database_unavailable_when_connect_fails(
        self, tmp_path: Path
    ) -> None:
        missing_file = (tmp_path / "missing-folder" / "arena.sqlite3").as_posix()
        database = Database(
            build_database_settings(f"sqlite+aiosqlite:///{missing_file}")
        )

        with pytest.raises(AppException) as error:
            await database.check_connection()

        assert error.value.error_code == AppErrorCode.DATABASE_UNAVAILABLE
        await database.close()

    @pytest.mark.asyncio
    async def test_close_disposes_the_engine(self, database: Database) -> None:
        with patch.object(
            AsyncEngine, "dispose", new_callable=AsyncMock
        ) as dispose_mock:
            await database.close()

        dispose_mock.assert_awaited_once()

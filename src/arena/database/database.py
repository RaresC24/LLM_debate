from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from sqlalchemy import event, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from arena.config.logging import get_logger
from arena.config.settings import DatabaseSettings
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException

logger = get_logger(__name__)

# How long a write waits for another connection's lock before it fails.
DATABASE_LOCK_TIMEOUT_SECONDS = 30
DATABASE_ENABLE_FOREIGN_KEYS = "PRAGMA foreign_keys=ON"


class Database:
    """
    Connections and transactions of the app's SQLite database.

    Created once at startup and closed at shutdown; no connection is opened before
    the first query.
    """

    def __init__(self, database_settings: DatabaseSettings) -> None:
        """
        :param database_settings: SQLAlchemy URL of the database
        """
        self._engine = create_async_engine(
            database_settings.connection_string.get_secret_value(),
            connect_args={"timeout": DATABASE_LOCK_TIMEOUT_SECONDS},
        )
        event.listen(self._engine.sync_engine, "connect", self._enable_foreign_keys)
        self._session_factory = async_sessionmaker(
            bind=self._engine, expire_on_commit=False
        )

    @asynccontextmanager
    async def transactional_scope(self) -> AsyncIterator[AsyncSession]:
        """
        Open a session in one transaction, committed when the block ends.

        Leaving the block by an exception closes the session, which rolls the
        transaction back; the exception goes on unchanged.

        :return: Session to build the transaction's repositories on
        :raises AppException: DATABASE_QUERY_FAILED when the commit fails
        """
        async with self._session_factory() as db_session:
            yield db_session
            try:
                await db_session.commit()
            except SQLAlchemyError as error:
                logger.exception("Committing the transaction failed")
                raise AppException(AppErrorCode.DATABASE_QUERY_FAILED) from error

    async def check_connection(self) -> None:
        """
        Run a trivial query to prove the database answers.

        :raises AppException: DATABASE_UNAVAILABLE when it doesn't
        """
        try:
            async with self._engine.connect() as connection:
                await connection.execute(text("SELECT 1"))
        except SQLAlchemyError as error:
            logger.exception("Database connection check failed")
            raise AppException(AppErrorCode.DATABASE_UNAVAILABLE) from error

    async def close(self) -> None:
        """
        Close every pooled connection.
        """
        await self._engine.dispose()

    @staticmethod
    def _enable_foreign_keys(dbapi_connection: Any, connection_record: Any) -> None:
        """
        Turn foreign-key checks on, which SQLite leaves off on every new connection.

        :param dbapi_connection: The new driver connection
        :param connection_record: SQLAlchemy's record of it (unused)
        """
        cursor = dbapi_connection.cursor()
        cursor.execute(DATABASE_ENABLE_FOREIGN_KEYS)
        cursor.close()

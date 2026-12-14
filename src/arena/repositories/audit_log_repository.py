from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from arena.config.logging import get_logger
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.schemas.audit_log import AuditLogSchema

logger = get_logger(__name__)


class AuditLogRepository:
    """Appends to and reads the audit log inside one transaction; built per one."""

    def __init__(self, db_session: AsyncSession) -> None:
        """
        :param db_session: Session of the transaction the queries run in
        """
        self._db_session = db_session

    async def append(self, audit_line: AuditLogSchema) -> None:
        """
        :param audit_line: The line to append
        :raises AppException: DATABASE_QUERY_FAILED when the write fails
        """
        try:
            self._db_session.add(audit_line)
            await self._db_session.flush()
        except SQLAlchemyError as error:
            logger.exception("Appending to the audit log failed")
            raise AppException(AppErrorCode.DATABASE_QUERY_FAILED) from error

    async def list_latest(self, limit: int) -> list[AuditLogSchema]:
        """
        :param limit: Most lines to return
        :return: The latest lines, oldest first
        :raises AppException: DATABASE_QUERY_FAILED when the query fails
        """
        try:
            audit_lines = await self._db_session.scalars(
                select(AuditLogSchema).order_by(AuditLogSchema.id.desc()).limit(limit)
            )
            return list(reversed(list(audit_lines)))
        except SQLAlchemyError as error:
            logger.exception("Reading the audit log failed")
            raise AppException(AppErrorCode.DATABASE_QUERY_FAILED) from error

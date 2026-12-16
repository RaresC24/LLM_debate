from collections.abc import Iterator, Sequence
from contextlib import contextmanager

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from arena.config.logging import get_logger
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.schemas.ledger import AuditLogSchema, LedgerEntrySchema, LedgerRevisionSchema

logger = get_logger(__name__)


class LedgerRepository:
    """Reads and writes the ledger tables inside one transaction; built per one."""

    def __init__(self, db_session: AsyncSession) -> None:
        """
        :param db_session: Session of the transaction the queries run in
        """
        self._db_session = db_session

    async def find_entry(
        self, debate_id: str, claim_id: str
    ) -> LedgerEntrySchema | None:
        """
        :param debate_id: Debate the claim was made in
        :param claim_id: Id of the claim
        :return: The claim's entry; None when the ledger has none
        :raises AppException: DATABASE_QUERY_FAILED when the query fails
        """
        with self._translate_errors():
            return await self._db_session.scalar(
                select(LedgerEntrySchema).where(
                    LedgerEntrySchema.debate_id == debate_id,
                    LedgerEntrySchema.claim_id == claim_id,
                )
            )

    async def find_entry_by_id(self, entry_id: int) -> LedgerEntrySchema | None:
        """
        :param entry_id: Row id of the entry
        :return: The entry; None when there is no such row
        :raises AppException: DATABASE_QUERY_FAILED when the query fails
        """
        with self._translate_errors():
            return await self._db_session.get(LedgerEntrySchema, entry_id)

    async def list_entries(self, debate_id: str) -> list[LedgerEntrySchema]:
        """
        :param debate_id: Debate whose entries are listed
        :return: The debate's entries, in the order they were first recorded
        :raises AppException: DATABASE_QUERY_FAILED when the query fails
        """
        with self._translate_errors():
            entries = await self._db_session.scalars(
                select(LedgerEntrySchema)
                .where(LedgerEntrySchema.debate_id == debate_id)
                .order_by(LedgerEntrySchema.id)
            )
            return list(entries)

    async def find_revision_by_idempotency_key(
        self, idempotency_key: str
    ) -> LedgerRevisionSchema | None:
        """
        :param idempotency_key: Key the write was sent with
        :return: The revision that key wrote; None when it wrote nothing yet
        :raises AppException: DATABASE_QUERY_FAILED when the query fails
        """
        with self._translate_errors():
            return await self._db_session.scalar(
                select(LedgerRevisionSchema).where(
                    LedgerRevisionSchema.idempotency_key == idempotency_key
                )
            )

    async def list_revisions(
        self, entry_ids: Sequence[int]
    ) -> list[LedgerRevisionSchema]:
        """
        :param entry_ids: Row ids of the entries whose revisions are listed
        :return: Their revisions, grouped by entry, oldest first
        :raises AppException: DATABASE_QUERY_FAILED when the query fails
        """
        with self._translate_errors():
            revisions = await self._db_session.scalars(
                select(LedgerRevisionSchema)
                .where(LedgerRevisionSchema.entry_id.in_(entry_ids))
                .order_by(LedgerRevisionSchema.entry_id, LedgerRevisionSchema.revision)
            )
            return list(revisions)

    async def save_entry(self, entry: LedgerEntrySchema) -> None:
        """
        Write a new or changed entry now, and reload the values the database sets
        (row id and timestamps).

        :param entry: The entry
        :raises AppException: DATABASE_QUERY_FAILED when the write fails
        """
        with self._translate_errors():
            self._db_session.add(entry)
            await self._db_session.flush()
            await self._db_session.refresh(entry)

    async def add_revision(self, revision: LedgerRevisionSchema) -> None:
        """
        Write a revision now; the database refuses to change it afterwards.

        :param revision: The revision
        :raises AppException: DATABASE_QUERY_FAILED when the write fails
        """
        with self._translate_errors():
            self._db_session.add(revision)
            await self._db_session.flush()

    @staticmethod
    @contextmanager
    def _translate_errors() -> Iterator[None]:
        """Turn a database error into DATABASE_QUERY_FAILED, logged with its cause."""
        try:
            yield
        except SQLAlchemyError as error:
            logger.exception("A ledger query failed")
            raise AppException(AppErrorCode.DATABASE_QUERY_FAILED) from error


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

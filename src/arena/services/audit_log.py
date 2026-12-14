from collections.abc import Mapping
from typing import Any

from pydantic_core import to_jsonable_python

from arena.database.database import Database
from arena.models.policy import AgentRole, AuditEntryModel, AuditOutcome
from arena.repositories.audit_log_repository import AuditLogRepository
from arena.schemas.audit_log import AuditLogSchema

# Never written to the log: a token is a credential, even an expired one.
AUDIT_REDACTED_ARGUMENTS = frozenset({"write_token"})


class AuditLogService:
    """
    The append-only record of every write and every refused call, for checking
    afterwards who changed what. Built per call.
    """

    def __init__(self, database: Database) -> None:
        """
        :param database: Database that holds the audit log
        """
        self._database = database

    async def record(
        self,
        role: AgentRole | None,
        tool: str,
        scope: tuple[str, ...] | None,
        outcome: AuditOutcome,
        error_code: str | None,
        arguments: Mapping[str, Any],
    ) -> None:
        """
        Append one line, in its own transaction, so it is kept even when the call
        it records failed.

        :param role: Role of the caller; None when unknown
        :param tool: Tool called
        :param scope: What a write targets; None for reads
        :param outcome: How the call ended
        :param error_code: Error code name when it didn't succeed
        :param arguments: Arguments of the call; the write token is left out
        :raises AppException: DATABASE_QUERY_FAILED when the write fails
        """
        audit_line = AuditLogSchema(
            role=role.value if role is not None else None,
            tool=tool,
            scope="/".join(scope) if scope is not None else None,
            outcome=outcome.value,
            error_code=error_code,
            arguments=to_jsonable_python(
                {
                    name: value
                    for name, value in arguments.items()
                    if name not in AUDIT_REDACTED_ARGUMENTS
                }
            ),
        )
        async with self._database.transactional_scope() as db_session:
            await AuditLogRepository(db_session).append(audit_line)

    async def list_latest(self, limit: int) -> list[AuditEntryModel]:
        """
        :param limit: Most lines to return
        :return: The latest lines, oldest first
        :raises AppException: DATABASE_QUERY_FAILED when the query fails
        """
        async with self._database.transactional_scope() as db_session:
            audit_lines = await AuditLogRepository(db_session).list_latest(limit)
        return [
            AuditEntryModel(
                role=AgentRole(line.role) if line.role is not None else None,
                tool=line.tool,
                scope=line.scope,
                outcome=AuditOutcome(line.outcome),
                error_code=line.error_code,
                arguments=line.arguments,
                created_at=line.created_at,
            )
            for line in audit_lines
        ]

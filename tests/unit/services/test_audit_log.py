import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from arena.database.database import Database
from arena.models.ledger import VerdictLabel, VerdictModel
from arena.models.safety import AgentRole, AuditOutcome
from arena.services.audit_log import AuditLogService


class TestAuditLogService:
    @pytest.mark.asyncio
    async def test_record_keeps_the_arguments_without_the_write_token(
        self, migrated_database: Database
    ) -> None:
        audit_log_service = AuditLogService(migrated_database)

        await audit_log_service.record(
            AgentRole.VERIFIER,
            "ledger_add",
            ("debate-1", "t1-c1"),
            AuditOutcome.ALLOWED,
            None,
            {
                "claim_id": "t1-c1",
                "verdict": VerdictModel(label=VerdictLabel.SUPPORTED, rationale="ok"),
                "write_token": "1800000000.secret-signature",
            },
        )
        (audit_entry,) = await audit_log_service.list_latest(10)

        assert audit_entry.role is AgentRole.VERIFIER
        assert audit_entry.scope == "debate-1/t1-c1"
        assert audit_entry.outcome is AuditOutcome.ALLOWED
        assert "write_token" not in audit_entry.arguments
        assert audit_entry.arguments["verdict"]["label"] == "Supported"

    @pytest.mark.asyncio
    async def test_list_latest_returns_the_newest_lines_oldest_first(
        self, migrated_database: Database
    ) -> None:
        audit_log_service = AuditLogService(migrated_database)
        for tool in ("ledger_add", "ledger_update", "ingest"):
            await audit_log_service.record(
                None, tool, None, AuditOutcome.REFUSED, "ROLE_UNKNOWN", {}
            )

        audit_entries = await audit_log_service.list_latest(2)

        assert [entry.tool for entry in audit_entries] == ["ledger_update", "ingest"]

    @pytest.mark.parametrize(
        "statement",
        ["UPDATE audit_log SET outcome = 'allowed'", "DELETE FROM audit_log"],
    )
    @pytest.mark.asyncio
    async def test_lines_cannot_be_changed_or_deleted(
        self, migrated_database: Database, statement: str
    ) -> None:
        await AuditLogService(migrated_database).record(
            AgentRole.DEBATER, "ledger_add", None, AuditOutcome.REFUSED, None, {}
        )

        with pytest.raises(IntegrityError, match="append-only"):
            async with migrated_database.transactional_scope() as db_session:
                await db_session.execute(text(statement))

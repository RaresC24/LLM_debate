import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from arena.database.database import Database
from tests.unit.conftest import downgrade_to_base

MIGRATED_TABLES = {
    "ledger_entries",
    "ledger_revisions",
    "audit_log",
    "web_searches",
    "web_pages",
}


async def list_tables(database: Database) -> set[str]:
    async with database.transactional_scope() as db_session:
        table_names = await db_session.scalars(
            text("SELECT name FROM sqlite_master WHERE type = 'table'")
        )
        return set(table_names) - {"sqlite_sequence"}


async def add_ledger_entry(database: Database) -> None:
    async with database.transactional_scope() as db_session:
        await db_session.execute(
            text(
                "INSERT INTO ledger_entries (debate_id, claim_id, turn_id, speaker, "
                "claim_text, status, label, quotes, urls, rationale, revision) VALUES "
                "('d1', 'c1', 't1', 'PRO', 'claim', 'checked', 'Supported', '[]', "
                "'[]', 'why', 1)"
            )
        )
        await db_session.execute(
            text(
                "INSERT INTO ledger_revisions (entry_id, revision, status, label, "
                "quotes, urls, rationale, reason, idempotency_key, request_hash) "
                "VALUES (1, 1, 'checked', 'Supported', '[]', '[]', 'why', 'first', "
                "'key-00001', 'hash')"
            )
        )


class TestMigrations:
    @pytest.mark.asyncio
    async def test_upgrade_creates_every_table(
        self, migrated_database: Database
    ) -> None:
        assert await list_tables(migrated_database) == MIGRATED_TABLES

    @pytest.mark.asyncio
    async def test_downgrade_removes_everything_upgrade_created(
        self, migrated_database: Database
    ) -> None:
        async with migrated_database.transactional_scope() as db_session:
            connection = await db_session.connection()
            await connection.run_sync(downgrade_to_base)

        assert await list_tables(migrated_database) == set()

    @pytest.mark.asyncio
    async def test_ledger_revisions_cannot_be_changed(
        self, migrated_database: Database
    ) -> None:
        await add_ledger_entry(migrated_database)

        with pytest.raises(IntegrityError, match="append-only"):
            async with migrated_database.transactional_scope() as db_session:
                await db_session.execute(
                    text("UPDATE ledger_revisions SET label = 'Refuted-major'")
                )

    @pytest.mark.asyncio
    async def test_ledger_entries_refuse_an_unknown_label(
        self, migrated_database: Database
    ) -> None:
        with pytest.raises(IntegrityError):
            async with migrated_database.transactional_scope() as db_session:
                await db_session.execute(
                    text(
                        "INSERT INTO ledger_entries (debate_id, claim_id, turn_id, "
                        "speaker, claim_text, status, label, quotes, urls, rationale, "
                        "revision) VALUES ('d1', 'c1', 't1', 'PRO', 'claim', "
                        "'checked', 'Probably true', '[]', '[]', 'why', 1)"
                    )
                )

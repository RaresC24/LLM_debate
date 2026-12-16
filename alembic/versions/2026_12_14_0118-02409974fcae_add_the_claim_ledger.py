"""add the claim ledger

Revision ID: 02409974fcae
Revises:
Create Date: 2026-12-14 01:18:42.315907
"""

from collections.abc import Sequence

from alembic import op

revision: str = "02409974fcae"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

VERDICT_LABELS = "'Supported', 'Refuted-minor', 'Refuted-major', 'Unverifiable'"
LEDGER_STATUSES = "'checked', 'retracted', 'overturned', 'upheld'"


def upgrade() -> None:
    """Apply the schema change."""
    op.execute(
        f"""
        CREATE TABLE ledger_entries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            debate_id VARCHAR NOT NULL,
            claim_id VARCHAR NOT NULL,
            turn_id VARCHAR NOT NULL,
            speaker VARCHAR NOT NULL CHECK (speaker IN ('PRO', 'CON')),
            claim_text VARCHAR NOT NULL,
            status VARCHAR NOT NULL CHECK (status IN ({LEDGER_STATUSES})),
            label VARCHAR NOT NULL CHECK (label IN ({VERDICT_LABELS})),
            quotes JSON NOT NULL,
            urls JSON NOT NULL,
            rationale VARCHAR NOT NULL,
            confidence FLOAT CHECK (confidence BETWEEN 0 AND 1),
            revision INTEGER NOT NULL CHECK (revision >= 1),
            created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE (debate_id, claim_id)
        )
        """
    )
    op.execute("CREATE INDEX ix_ledger_entries_debate_id ON ledger_entries (debate_id)")
    op.execute(
        f"""
        CREATE TABLE ledger_revisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entry_id INTEGER NOT NULL
                REFERENCES ledger_entries (id) ON DELETE CASCADE,
            revision INTEGER NOT NULL CHECK (revision >= 1),
            status VARCHAR NOT NULL CHECK (status IN ({LEDGER_STATUSES})),
            label VARCHAR NOT NULL CHECK (label IN ({VERDICT_LABELS})),
            quotes JSON NOT NULL,
            urls JSON NOT NULL,
            rationale VARCHAR NOT NULL,
            confidence FLOAT CHECK (confidence BETWEEN 0 AND 1),
            reason VARCHAR NOT NULL,
            idempotency_key VARCHAR NOT NULL UNIQUE,
            request_hash VARCHAR NOT NULL,
            created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE (entry_id, revision)
        )
        """
    )
    # Revisions are history: once written, the database refuses to change them.
    op.execute(
        """
        CREATE TRIGGER ledger_revisions_no_update BEFORE UPDATE ON ledger_revisions
        BEGIN
            SELECT RAISE(ABORT, 'ledger revisions are append-only');
        END
        """
    )


def downgrade() -> None:
    """Undo exactly what upgrade() does."""
    op.execute("DROP TRIGGER ledger_revisions_no_update")
    op.execute("DROP TABLE ledger_revisions")
    op.execute("DROP INDEX ix_ledger_entries_debate_id")
    op.execute("DROP TABLE ledger_entries")

"""add the audit log

Revision ID: 57f40c9134cb
Revises: 02409974fcae
Create Date: 2026-12-14 08:43:05.844210
"""

from collections.abc import Sequence

from alembic import op

revision: str = "57f40c9134cb"
down_revision: str | Sequence[str] | None = "02409974fcae"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Apply the schema change."""
    op.execute(
        """
        CREATE TABLE audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            role VARCHAR CHECK (role IN ('debater', 'verifier', 'judge')),
            tool VARCHAR NOT NULL,
            scope VARCHAR,
            outcome VARCHAR NOT NULL
                CHECK (outcome IN ('allowed', 'refused', 'failed')),
            error_code VARCHAR,
            arguments JSON NOT NULL,
            created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    # Append-only: the database refuses to change or delete a line once written.
    op.execute(
        """
        CREATE TRIGGER audit_log_no_update BEFORE UPDATE ON audit_log
        BEGIN
            SELECT RAISE(ABORT, 'the audit log is append-only');
        END
        """
    )
    op.execute(
        """
        CREATE TRIGGER audit_log_no_delete BEFORE DELETE ON audit_log
        BEGIN
            SELECT RAISE(ABORT, 'the audit log is append-only');
        END
        """
    )


def downgrade() -> None:
    """Undo exactly what upgrade() does."""
    op.execute("DROP TRIGGER audit_log_no_delete")
    op.execute("DROP TRIGGER audit_log_no_update")
    op.execute("DROP TABLE audit_log")

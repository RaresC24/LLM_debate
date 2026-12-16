"""create web_searches table

Revision ID: 9da293d3e109
Revises: 57f40c9134cb
Create Date: 2026-12-13 23:18:59.590658
"""

from collections.abc import Sequence

from alembic import op

revision: str = "9da293d3e109"
down_revision: str | Sequence[str] | None = "57f40c9134cb"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Apply the schema change."""
    # provider_name lists the values of SearchProviderName.
    op.execute(
        """
        CREATE TABLE web_searches (
            web_search_id CHAR(32) NOT NULL PRIMARY KEY,
            provider_name TEXT NOT NULL
                CONSTRAINT ck_web_searches_provider_name
                CHECK (
                    provider_name IN (
                        'duckduckgo', 'wikipedia', 'tavily', 'exa', 'brave'
                    )
                ),
            query TEXT NOT NULL,
            result_count INTEGER NOT NULL,
            search_results JSON NOT NULL,
            created_at DATETIME NOT NULL DEFAULT (CURRENT_TIMESTAMP),
            updated_at DATETIME NOT NULL DEFAULT (CURRENT_TIMESTAMP)
        )
        """
    )
    op.execute(
        """
        CREATE UNIQUE INDEX uq_web_searches_provider_name_query_result_count
        ON web_searches (provider_name, query, result_count)
        """
    )


def downgrade() -> None:
    """Undo exactly what upgrade() does."""
    op.execute("DROP INDEX uq_web_searches_provider_name_query_result_count")
    op.execute("DROP TABLE web_searches")

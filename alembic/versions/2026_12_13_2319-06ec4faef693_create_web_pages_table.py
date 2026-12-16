"""create web_pages table

Revision ID: 06ec4faef693
Revises: 9da293d3e109
Create Date: 2026-12-13 23:19:00.765612
"""

from collections.abc import Sequence

from alembic import op

revision: str = "06ec4faef693"
down_revision: str | Sequence[str] | None = "9da293d3e109"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Apply the schema change."""
    # content_type lists the values of PageContentType.
    op.execute(
        """
        CREATE TABLE web_pages (
            web_page_id CHAR(32) NOT NULL PRIMARY KEY,
            source_url TEXT NOT NULL,
            final_url TEXT NOT NULL,
            title TEXT,
            text TEXT NOT NULL,
            published_on DATE,
            content_type TEXT NOT NULL
                CONSTRAINT ck_web_pages_content_type
                CHECK (content_type IN ('html', 'pdf')),
            fetched_at DATETIME NOT NULL,
            created_at DATETIME NOT NULL DEFAULT (CURRENT_TIMESTAMP),
            updated_at DATETIME NOT NULL DEFAULT (CURRENT_TIMESTAMP)
        )
        """
    )
    op.execute("CREATE UNIQUE INDEX uq_web_pages_source_url ON web_pages (source_url)")


def downgrade() -> None:
    """Undo exactly what upgrade() does."""
    op.execute("DROP INDEX uq_web_pages_source_url")
    op.execute("DROP TABLE web_pages")

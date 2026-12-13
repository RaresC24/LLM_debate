from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from arena.schemas.base import Auditable, Base


class LedgerEntrySchema(Auditable, Base):
    """
    A checked claim as it stands now. Every write also adds a `LedgerRevisionSchema`
    row, so earlier versions are never lost.
    """

    __tablename__ = "ledger_entries"
    __table_args__ = (UniqueConstraint("debate_id", "claim_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    debate_id: Mapped[str] = mapped_column(String, index=True)
    claim_id: Mapped[str] = mapped_column(String)
    turn_id: Mapped[str] = mapped_column(String)
    speaker: Mapped[str] = mapped_column(String)
    claim_text: Mapped[str] = mapped_column(String)
    status: Mapped[str] = mapped_column(String)
    label: Mapped[str] = mapped_column(String)
    quotes: Mapped[list[Any]] = mapped_column(JSON)
    urls: Mapped[list[Any]] = mapped_column(JSON)
    rationale: Mapped[str] = mapped_column(String)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    revision: Mapped[int] = mapped_column(Integer)


class LedgerRevisionSchema(Base):
    """
    One write to a ledger entry, never changed afterwards. Its idempotency key makes
    a retried write return the first result instead of writing again.
    """

    __tablename__ = "ledger_revisions"
    __table_args__ = (UniqueConstraint("entry_id", "revision"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    entry_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("ledger_entries.id", ondelete="CASCADE")
    )
    revision: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String)
    label: Mapped[str] = mapped_column(String)
    quotes: Mapped[list[Any]] = mapped_column(JSON)
    urls: Mapped[list[Any]] = mapped_column(JSON)
    rationale: Mapped[str] = mapped_column(String)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    reason: Mapped[str] = mapped_column(String)
    idempotency_key: Mapped[str] = mapped_column(String, unique=True)
    request_hash: Mapped[str] = mapped_column(String)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

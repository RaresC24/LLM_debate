from datetime import date, datetime
from uuid import UUID, uuid4

from sqlalchemy import Date, DateTime, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from arena.schemas.base import Auditable, Base


class WebPage(Auditable, Base):
    """
    One fetched page as text, kept in the web cache so it is downloaded once and a
    frozen run reads the same text.

    `final_url` is the address the text was read from after redirects, so a cached
    page that came from a fact-check site is still refused while the blocklist is on.
    """

    __tablename__ = "web_pages"

    web_page_id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    source_url: Mapped[str] = mapped_column(Text)
    final_url: Mapped[str] = mapped_column(Text)
    title: Mapped[str | None] = mapped_column(Text)
    text: Mapped[str] = mapped_column(Text)
    published_on: Mapped[date | None] = mapped_column(Date)
    content_type: Mapped[str] = mapped_column(Text)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

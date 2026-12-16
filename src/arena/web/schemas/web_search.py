from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import JSON, Integer, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from arena.schemas.base import Auditable, Base


class WebSearch(Auditable, Base):
    """
    One search provider's answer to one search, kept in the web cache so the same
    search is never sent twice and a frozen run repeats it exactly.
    """

    __tablename__ = "web_searches"

    web_search_id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    provider_name: Mapped[str] = mapped_column(Text)
    query: Mapped[str] = mapped_column(Text)
    result_count: Mapped[int] = mapped_column(Integer)
    search_results: Mapped[list[dict[str, Any]]] = mapped_column(JSON)

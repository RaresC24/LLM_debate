from datetime import date, datetime
from pathlib import Path
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from arena.models.motion import DebateSide
from arena.web.constants.web_constants import WEB_SEARCH_MAX_QUERY_CHARS
from arena.web.models.search import SearchProviderName

RESEARCH_MAX_QUERIES_PER_SIDE = 5

ResearchQuery = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=WEB_SEARCH_MAX_QUERY_CHARS
    ),
]


class ResearchQueriesModel(BaseModel):
    """The search queries a model writes to find evidence on both sides of a motion."""

    model_config = ConfigDict(frozen=True)

    pro_queries: list[ResearchQuery] = Field(
        min_length=1,
        max_length=RESEARCH_MAX_QUERIES_PER_SIDE,
        description="Web search queries that find evidence supporting the motion",
    )
    con_queries: list[ResearchQuery] = Field(
        min_length=1,
        max_length=RESEARCH_MAX_QUERIES_PER_SIDE,
        description="Web search queries that find evidence against the motion",
    )


class ResearchEvidenceModel(BaseModel):
    """One page the research found for a motion: a line of the research file."""

    model_config = ConfigDict(frozen=True)

    motion_id: UUID = Field(description="Motion the page was found for")
    debate_sides: list[DebateSide] = Field(
        min_length=1, description="Sides whose queries found the page"
    )
    query: str = Field(description="First query that found the page")
    provider_name: SearchProviderName = Field(
        description="Search provider that found the page for that query"
    )
    source_url: str = Field(description="URL of the page")
    title: str | None = Field(description="Title of the page; None when it has none")
    text: str = Field(min_length=1, description="Main text of the page")
    published_on: date | None = Field(
        description="Publication date found in the page; None when it shows none"
    )
    fetched_at: datetime = Field(description="When the page was downloaded (UTC)")


class ResearchSummaryModel(BaseModel):
    """What one research run found and where it wrote it."""

    model_config = ConfigDict(frozen=True)

    motion_id: UUID = Field(description="Motion that was researched")
    research_file: Path = Field(description="JSON-lines file the evidence went to")
    query_count: int = Field(ge=0, description="Search queries the model wrote")
    failed_search_count: int = Field(ge=0, description="Searches that failed")
    page_count: int = Field(ge=0, description="Distinct pages the searches found")
    failed_page_count: int = Field(ge=0, description="Pages that couldn't be read")
    duplicate_text_count: int = Field(
        ge=0, description="Pages left out because another URL had the same text"
    )
    evidence_count: int = Field(ge=0, description="Pages written to the file")

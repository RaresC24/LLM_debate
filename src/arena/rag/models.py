from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Self
from urllib.parse import urlsplit

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Corpus(StrEnum):
    EVIDENCE = "evidence"
    FACTCHECKS = "factchecks"
    LEDGER = "ledger"


class Chunking(StrEnum):
    FIXED = "fixed"
    SENTENCE_WINDOW = "sentence-window"
    SEMANTIC = "semantic"
    CONTEXTUAL = "contextual"


class Method(StrEnum):
    BM25 = "bm25"
    DENSE = "r1"
    HYBRID = "r2"
    RERANK = "r3"
    HYDE = "r6"
    CORRECTIVE = "r7"


def utc_date(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


class SourceMetadata(BaseModel):
    url: NonEmptyText = Field(validation_alias=AliasChoices("url", "source_url"))
    title: str = ""
    domain: str = ""
    motion: str | None = Field(
        default=None, validation_alias=AliasChoices("motion", "motion_id")
    )
    debate_id: str | None = None
    published_at: datetime | None = Field(
        default=None,
        validation_alias=AliasChoices("published_at", "published_date", "date"),
    )
    claim: str | None = Field(
        default=None, validation_alias=AliasChoices("claim", "claimReviewed")
    )
    verdict: str | None = Field(
        default=None,
        validation_alias=AliasChoices("verdict", "rating", "textualRating"),
    )

    @field_validator("published_at")
    @classmethod
    def normalize_date(cls, value: datetime | None) -> datetime | None:
        return utc_date(value)

    @model_validator(mode="after")
    def normalize_source(self) -> Self:
        self.domain = (self.domain.strip() or urlsplit(self.url).hostname or "").lower()
        return self


class Document(SourceMetadata):
    """A P1 research page, a fact-check, or a reference to a ledger entry."""

    text: NonEmptyText = Field(
        validation_alias=AliasChoices("text", "content", "body", "markdown", "quote")
    )


class Chunk(SourceMetadata):
    """A source passage and offsets into the normalized document."""

    point_id: str
    document_id: str
    chunk_index: int
    text: NonEmptyText
    start: int
    end: int


class Evidence(Chunk):
    """A ranked citable passage. Scores are specific to their retrieval method."""

    score: float
    retrieval_score: float | None = None


class SearchFilters(BaseModel):
    model_config = ConfigDict(frozen=True)

    motion: str | None = None
    domain: str | None = None
    debate_id: str | None = None
    published_from: datetime | None = None
    published_to: datetime | None = None

    @field_validator("published_from", "published_to")
    @classmethod
    def normalize_date(cls, value: datetime | None) -> datetime | None:
        return utc_date(value)

    @model_validator(mode="after")
    def validate_order(self) -> Self:
        if (
            self.published_from
            and self.published_to
            and self.published_from > self.published_to
        ):
            raise ValueError("published_from must be on or before published_to")
        return self


class SearchRequest(BaseModel):
    query: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)
    ]
    corpus: Corpus = Corpus.EVIDENCE
    method: Method = Method.RERANK
    limit: int = Field(default=5, ge=1, le=100)
    filters: SearchFilters = Field(default_factory=SearchFilters)

    @model_validator(mode="after")
    def require_ledger_scope(self) -> Self:
        if self.corpus is Corpus.LEDGER and not self.filters.debate_id:
            raise ValueError("Ledger retrieval requires a debate_id")
        return self


class SearchResult(BaseModel):
    method: Method
    evidence: list[Evidence]
    needs_web: bool = False

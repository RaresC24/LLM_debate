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

from .constants import DEFAULT_RESULTS

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
QueryText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)
]


class Corpus(StrEnum):
    """Logical collection used to store and find a particular kind of evidence."""

    EVIDENCE = "evidence"
    FACTCHECKS = "factchecks"
    LEDGER = "ledger"


class Chunking(StrEnum):
    """Available strategies for choosing passage boundaries during ingestion."""

    FIXED = "fixed"
    SENTENCE_WINDOW = "sentence-window"
    SEMANTIC = "semantic"
    CONTEXTUAL = "contextual"


class Method(StrEnum):
    """Retrieval methods accepted by the search request."""

    BM25 = "bm25"
    DENSE = "r1"
    HYBRID = "r2"
    RERANK = "r3"
    HYDE = "r6"
    CORRECTIVE = "r7"


def utc_date(value: datetime | None) -> datetime | None:
    """Convert a datetime to UTC and preserve missing values.

    Args:
        value: An aware datetime, a naive datetime, or None.

    Returns:
        UTC datetime or None. Naive values are interpreted as UTC.
    """
    # Use the same timezone policy for stored dates and filter bounds.
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


class SourceMetadata(BaseModel):
    """Citation fields shared by documents, chunks, and search results."""

    url: NonEmptyText = Field(validation_alias=AliasChoices("url", "source_url"))
    title: str = ""
    domain: str = ""
    motion: str | None = Field(
        default=None, validation_alias=AliasChoices("motion", "motion_id")
    )
    debate_id: str | None = None
    published_at: datetime | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "published_at", "published_date", "date", "published_on"
        ),
    )
    claim: str | None = Field(
        default=None, validation_alias=AliasChoices("claim", "claimReviewed")
    )
    verdict: str | None = Field(
        default=None,
        validation_alias=AliasChoices("verdict", "rating", "textualRating"),
    )

    @field_validator("title", mode="before")
    @classmethod
    def validate_title(cls, value: object) -> object:
        """
        Read a missing title as an empty one.

        :param value: The title as given; P1's research files write null for a page
            without one
        :return: An empty string for None, else the value unchanged
        """
        return "" if value is None else value

    @field_validator("published_at")
    @classmethod
    def normalize_date(cls, value: datetime | None) -> datetime | None:
        """Normalize a source publication datetime during validation.

        Args:
            value: Parsed publication datetime, or None when missing.

        Returns:
            The datetime in UTC, or None.
        """
        # Use the same helper that normalizes search filter dates.
        return utc_date(value)

    @model_validator(mode="after")
    def normalize_source(self) -> Self:
        """Set the canonical lowercase source domain.

        Args:
            self: Source metadata after Pydantic has validated its fields.

        Returns:
            The same model with its normalized domain.
        """
        # Prefer the URL hostname, falling back to the supplied domain for URLs without
        # one.
        self.domain = (urlsplit(self.url).hostname or self.domain.strip()).lower()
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
    """Frozen metadata constraints that narrow eligible Qdrant points."""

    model_config = ConfigDict(frozen=True)

    motion: str | None = None
    domain: str | None = None
    debate_id: str | None = None
    published_from: datetime | None = None
    published_to: datetime | None = None

    @field_validator("published_from", "published_to")
    @classmethod
    def normalize_date(cls, value: datetime | None) -> datetime | None:
        """Normalize either publication date bound during validation.

        Args:
            value: Parsed lower or upper date bound, or None.

        Returns:
            The bound in UTC, or None for an open end.
        """
        # Matching timezones keep bound comparisons meaningful.
        return utc_date(value)

    @model_validator(mode="after")
    def validate_order(self) -> Self:
        """Reject a publication interval whose start is after its end.

        Args:
            self: Filters with normalized date bounds.

        Returns:
            The validated filters instance. Raises ValueError for reversed bounds.
        """
        # A request can supply just one bound, so compare only when both are set.
        if (
            self.published_from
            and self.published_to
            and self.published_from > self.published_to
        ):
            raise ValueError("published_from must be on or before published_to")
        return self


class SearchRequest(BaseModel):
    """Validated input for a search over one corpus and retrieval method."""

    query: QueryText
    corpus: Corpus = Corpus.EVIDENCE
    method: Method = Method.RERANK
    limit: int = Field(default=DEFAULT_RESULTS, ge=1, le=100)
    filters: SearchFilters = Field(default_factory=SearchFilters)

    @model_validator(mode="after")
    def require_ledger_scope(self) -> Self:
        """Require ledger searches to specify a debate ID.

        Args:
            self: Request with its parsed corpus and filters.

        Returns:
            The validated request. Raises ValueError for an unscoped ledger query.
        """
        # The ledger collection can hold passages from different debates.
        if self.corpus is Corpus.LEDGER and not self.filters.debate_id:
            raise ValueError("Ledger retrieval requires a debate_id")
        return self


class SearchResult(BaseModel):
    """Ranked evidence and the corrective method's web fallback signal."""

    method: Method
    evidence: list[Evidence]
    needs_web: bool = False

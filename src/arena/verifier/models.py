"""The verifier's data types. extra="forbid": a misspelled field is an error."""

from __future__ import annotations

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Side(StrEnum):
    PRO = "PRO"
    CON = "CON"


class Turn(Contract):
    debate_id: str
    turn_id: str
    speaker: str  # "A" or "B"
    side: Side
    round: int = Field(ge=1)
    text: str


class ClaimKind(StrEnum):
    FACTUAL = "factual"
    OPINION = "opinion"
    PREDICTION = "prediction"


class Claim(Contract):
    claim_id: str
    turn_id: str
    text: str  # a self-contained restatement of the claim
    kind: ClaimKind
    priority: int = Field(ge=1, le=3)  # 1 = check first
    has_number: bool = False
    named_source: str | None = None  # e.g. "a 2023 MIT study"


class Evidence(Contract):
    quote: str
    url: str
    title: str | None = None
    published: date | None = None
    score: float | None = None
    source: str  # "ledger" | "factcheck" | "local" | "web"


class VerdictLabel(StrEnum):
    SUPPORTED = "supported"
    REFUTED_MINOR = "refuted_minor"
    REFUTED_MAJOR = "refuted_major"
    UNVERIFIABLE = "unverifiable"


class Verdict(Contract):
    claim_id: str
    label: VerdictLabel
    quotes: list[str] = Field(default_factory=list)
    urls: list[str] = Field(default_factory=list)
    rationale: str
    confidence: float = Field(ge=0.0, le=1.0)


class SearchResult(Contract):
    """One web search hit (P1): a lead to follow, not evidence to quote."""

    title: str
    url: str
    snippet: str
    published: date | None = None


class Page(Contract):
    """A fetched web page (P1): the article text, without menus and ads."""

    url: str
    title: str | None = None
    published: date | None = None
    text: str


class LedgerEntry(Contract):
    """A claim checked before (P3's ledger), with its verdict. `score` is the
    lookup's match."""

    claim_id: str
    claim_text: str
    verdict: Verdict
    debate_id: str | None = None
    revision: int = 1
    score: float | None = None


class FactCheck(Contract):
    """A professional fact-check (P1's data/factchecks.jsonl, from ClaimReview
    markup). Not in the plan's list of core types; the closest fit for that file's
    records."""

    claim: str
    rating: str  # the publisher's own words: "False", "Mostly true", "Misleading", ...
    publisher: str
    url: str
    published: date | None = None
    score: float | None = None

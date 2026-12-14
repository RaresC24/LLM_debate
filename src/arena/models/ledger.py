from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class VerdictLabel(StrEnum):
    """What the verifier concluded about a claim; the refuted labels cost points."""

    SUPPORTED = "Supported"
    REFUTED_MINOR = "Refuted-minor"
    REFUTED_MAJOR = "Refuted-major"
    UNVERIFIABLE = "Unverifiable"


class LedgerStatus(StrEnum):
    """
    Where a checked claim stands in the debate. A refuted claim starts CHECKED; the
    debater then retracts it, or defends it and the recheck overturns or upholds it.
    """

    CHECKED = "checked"
    RETRACTED = "retracted"
    OVERTURNED = "overturned"
    UPHELD = "upheld"


class DebateSide(StrEnum):
    """The side of the debater who made a claim."""

    PRO = "PRO"
    CON = "CON"


class VerdictModel(BaseModel):
    """The verifier's verdict on one claim, with the evidence it rests on."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: VerdictLabel = Field(description="The verdict")
    quotes: list[str] = Field(
        default_factory=list, description="Passages the verdict rests on, word for word"
    )
    urls: list[str] = Field(
        default_factory=list, description="Pages the quotes come from"
    )
    rationale: str = Field(min_length=1, description="Why, in one or two sentences")
    confidence: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Share of the verifier's samples that agreed, e.g. 0.67 for 2 of 3",
    )


class LedgerRevisionModel(BaseModel):
    """One version of a ledger entry, kept when a later write changes it."""

    model_config = ConfigDict(frozen=True)

    revision: int = Field(ge=1, description="1 for the first verdict, then +1 a write")
    status: LedgerStatus = Field(description="Status after this write")
    verdict: VerdictModel = Field(description="Verdict after this write")
    reason: str = Field(description="Why this write was made")
    created_at: datetime = Field(description="When this write was made")


class LedgerEntryModel(BaseModel):
    """A checked claim of a debate, as it stands now."""

    model_config = ConfigDict(frozen=True)

    debate_id: str = Field(description="Debate the claim was made in")
    claim_id: str = Field(description="Id of the claim, unique in its debate")
    turn_id: str = Field(description="Turn the claim was made in")
    speaker: DebateSide = Field(description="Side of the debater who made it")
    claim_text: str = Field(description="The claim")
    status: LedgerStatus = Field(description="Where the claim stands now")
    verdict: VerdictModel = Field(description="The current verdict")
    revision: int = Field(ge=1, description="Number of the latest write")
    created_at: datetime = Field(description="When the claim was first recorded")
    updated_at: datetime = Field(description="When the claim last changed")
    history: list[LedgerRevisionModel] | None = Field(
        default=None,
        description="Every version, oldest first; None when it wasn't asked for",
    )


class LedgerAddRequestModel(BaseModel):
    """A first verdict on a claim, to record in the ledger."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    debate_id: str = Field(min_length=1, description="Debate the claim was made in")
    claim_id: str = Field(min_length=1, description="Id of the claim")
    turn_id: str = Field(min_length=1, description="Turn the claim was made in")
    speaker: DebateSide = Field(description="Side of the debater who made it")
    claim_text: str = Field(min_length=1, description="The claim")
    verdict: VerdictModel = Field(description="The verdict")
    idempotency_key: str = Field(
        min_length=8, description="Same key for every retry of this one write"
    )


class LedgerUpdateRequestModel(BaseModel):
    """A change to a recorded claim: a new verdict, a new status, or both."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    debate_id: str = Field(min_length=1, description="Debate the claim was made in")
    claim_id: str = Field(min_length=1, description="Id of the claim")
    verdict: VerdictModel | None = Field(
        default=None, description="The new verdict; None keeps the current one"
    )
    status: LedgerStatus | None = Field(
        default=None, description="The new status; None keeps the current one"
    )
    reason: str = Field(min_length=1, description="Why the entry changes")
    idempotency_key: str = Field(
        min_length=8, description="Same key for every retry of this one write"
    )


class DebateTurnModel(BaseModel):
    """One speech of a debate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    turn_id: str = Field(min_length=1, description="Id of the turn")
    round: int = Field(ge=0, description="Round number; 0 for closing statements")
    speaker: DebateSide = Field(description="Side that spoke")
    text: str = Field(description="What was said")


class TranscriptModel(BaseModel):
    """Everything said in a debate so far, in order."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    debate_id: str = Field(min_length=1, description="Id of the debate")
    motion: str = Field(min_length=1, description="The motion debated")
    turns: list[DebateTurnModel] = Field(description="The turns, oldest first")

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class ClaimKind(StrEnum):
    """What sort of statement a claim is, which decides whether it is checked."""

    FACTUAL = "factual"
    PREDICTION = "prediction"
    OPINION = "opinion"


class ClaimModel(BaseModel):
    """One checkable statement found in a debate turn."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    claim_id: str = Field(
        min_length=1, description="Unique id: the turn id plus a number"
    )
    turn_id: str = Field(min_length=1, description="Turn the claim was found in")
    text: str = Field(min_length=1, description="The claim, as one sentence")
    kind: ClaimKind = Field(description="Factual or prediction; opinions are dropped")
    priority: int = Field(
        ge=1, le=3, description="1 = check first: a number or a named source"
    )
    has_number: bool = Field(description="True when the claim states a number")
    named_source: str | None = Field(
        default=None, description="Source the claim cites, e.g. 'a 2023 MIT study'"
    )

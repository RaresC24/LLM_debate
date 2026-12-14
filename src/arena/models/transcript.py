from pydantic import BaseModel, ConfigDict, Field

from arena.models.ledger import DebateSide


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

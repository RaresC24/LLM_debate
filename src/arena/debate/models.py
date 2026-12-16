from enum import StrEnum
from typing import Literal, Self

from pydantic import BaseModel, Field, field_validator, model_validator

MAX_SPEECH_WORDS = 250

Side = Literal["PRO", "CON"]
SpeechKind = Literal["opening", "rebuttal"]
VerdictLabel = Literal["Supported", "Refuted-minor", "Refuted-major", "Unverifiable"]
ClaimStatus = Literal["open", "retracted", "upheld", "overturned", "final"]


class MemoryKind(StrEnum):
    """What a player remembers of the debate."""

    SUMMARY = "summary"  # short notes of everything, and the last speech
    TRIMMING = "trimming"  # only the last speeches, word for word


class TurnModel(BaseModel):
    """One finished speech."""

    side: Side = Field(description="Side that spoke")
    kind: SpeechKind = Field(description="Opening or rebuttal")
    text: str = Field(description="What was said")


class FoundClaimModel(BaseModel):
    """One fact the fact-checker found in a speech, with its verdict."""

    text: str = Field(description="The claim")
    label: VerdictLabel = Field(description="The fact-checker's verdict")
    reason: str = Field(default="", description="Why the verdict was given")

    @property
    def is_refuted(self) -> bool:
        """Whether the fact-checker called the claim false."""
        return self.label.startswith("Refuted")


class CheckedClaimModel(FoundClaimModel):
    """
    A found claim and what its player did about it.

    The status is `open` while a refuted claim waits for an answer. Then it is
    `retracted` (taken back), `upheld` (the defence failed) or `overturned` (the
    player was right). A claim that isn't refuted needs no answer and is `final`.
    """

    id: str = Field(description="Number of the claim in its debate, e.g. c3")
    turn: int = Field(ge=0, description="Speech it was found in; 0 is the first one")
    side: Side = Field(description="Side that made the claim")
    status: ClaimStatus = Field(description="Where the claim stands now")
    defence: str = Field(default="", description="The player's defence, if any")


class SpeechReplyModel(BaseModel):
    """What the model sends back when it is asked for a speech."""

    speech: str = Field(description="The speech")

    @field_validator("speech")
    @classmethod
    def check_length(cls, speech: str) -> str:
        """Refuse an empty speech and one over the word limit."""
        word_count = len(speech.split())
        if not 0 < word_count <= MAX_SPEECH_WORDS:
            raise ValueError(
                f"the speech has {word_count} words, not 1 to {MAX_SPEECH_WORDS}"
            )
        return speech.strip()


class AnswerReplyModel(BaseModel):
    """What the model sends back when one of its claims was refuted."""

    # First on purpose: the model writes the fields in order, so it thinks, then picks.
    thinking: str = Field(description="What the player knows about the claim")
    action: Literal["retract", "defend"] = Field(description="What the player does")
    defence: str = Field(description="Why the claim is true; empty for retract")

    @model_validator(mode="after")
    def check_defence(self) -> Self:
        """Refuse a defence without a text."""
        if self.action == "defend" and not self.defence.strip():
            raise ValueError("a defence needs a text")
        return self


class NotesReplyModel(BaseModel):
    """What the model sends back when it updates the summary of the debate."""

    notes: str = Field(min_length=1, description="The updated notes")


class MemoryScoreModel(BaseModel):
    """How well one memory did on the sample debate."""

    early_kept: int = Field(description="Points of the early speeches still there")
    early_total: int = Field(description="Points the early speeches had")
    late_kept: int = Field(description="Points of the last two speeches still there")
    late_total: int = Field(description="Points the last two speeches had")
    words: int = Field(description="Length of what the next player reads")
    seconds: float = Field(description="Time spent updating the memory")


class DebateScoreModel(BaseModel):
    """The scores of both sides, from 0 to 100, and the winner."""

    judge: dict[Side, float] | None = Field(description="None without a judge")
    facts: dict[Side, float] = Field(description="100 minus the penalties")
    final: dict[Side, float] | None = Field(description="None without a judge")
    winner: Literal["PRO", "CON", "tie", "not judged yet"] = Field(
        description="Side with the higher final score"
    )

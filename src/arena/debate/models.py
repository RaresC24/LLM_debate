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
    gave_up: bool = Field(
        default=False,
        description="The fact-checker got no usable verdict from its model, so the "
        "label only says that nothing was found out",
    )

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


class MemoryResultModel(BaseModel):
    """Every measurement of one memory."""

    memory: MemoryKind = Field(description="The memory measured")
    model_name: str = Field(description="Model that writes the summary")
    runs: list[MemoryScoreModel] = Field(description="One score for each repeat")


class DebateScoreModel(BaseModel):
    """The scores of both sides, from 0 to 100, and the winner."""

    judge: dict[Side, float] | None = Field(description="None without a judge")
    facts: dict[Side, float] = Field(description="100 minus the penalties")
    final: dict[Side, float] | None = Field(description="None without a judge")
    winner: Literal["PRO", "CON", "tie", "not judged yet"] = Field(
        description="Side with the higher final score"
    )
    summary: str = Field(default="", description="The judge's words on the debate")


class E7Condition(StrEnum):
    """How the fact-checker takes part in a debate of E7, our main experiment."""

    NO_VERIFIER = "no verifier"  # only the judge decides
    POST_HOC = "post-hoc"  # the same speeches, checked after the debate
    LIVE = "live"  # checked during the debate, and the players are told


class E7SettingsModel(BaseModel):
    """What must stay the same during one E7 run, or its debates can't be compared."""

    rounds: int = Field(description="Speeches each side gives")
    is_fake: bool = Field(description="Made-up verdicts and scores, only for testing")
    debater_model: str = Field(description="Model of both players")
    verifier_model: str = Field(description="Model of the fact-checker")
    judge_model: str = Field(description="Model of the judge")
    insult_checker: str = Field(description="Backend of the insult check")
    verifier_think: bool = Field(description="Whether the fact-checker's model thinks")
    verifier_tool_calls: int = Field(description="Searches allowed for one claim")
    verifier_samples: int = Field(description="Verdicts the fact-checker votes on")
    retrieval_method: str = Field(description="How the evidence is searched")


class E7DebateModel(BaseModel):
    """One finished debate of E7."""

    turns: list[TurnModel] = Field(description="Every speech, oldest first")
    claims: list[CheckedClaimModel] = Field(description="Every checked claim")
    insults: dict[Side, int] = Field(description="Speeches of each side with insults")
    judge: dict[Side, float] | None = Field(description="The judge's scores")
    seconds: float = Field(description="Time the debate took")


class E7PairModel(BaseModel):
    """
    One motion with one seed: a debate without the fact-checker, whose speeches are
    checked afterwards, and a debate with it. Saved after every part.
    """

    motion_id: str = Field(description="Id of the motion, as in data/motions.jsonl")
    motion: str = Field(description="The motion debated")
    seed: int = Field(description="Seed of the players")
    silent: E7DebateModel | None = Field(
        default=None, description="The debate where nobody checks; None until it's done"
    )
    checked_speeches: int = Field(
        default=0, description="Speeches of the silent debate checked afterwards so far"
    )
    live: E7DebateModel | None = Field(
        default=None, description="The debate with the fact-checker; None until done"
    )

    @property
    def is_finished(self) -> bool:
        """Whether both debates are done and every speech is checked."""
        return (
            self.silent is not None
            and self.checked_speeches == len(self.silent.turns)
            and self.live is not None
        )


class E7ResultModel(BaseModel):
    """The numbers of one condition of E7."""

    condition: E7Condition = Field(description="How the fact-checker took part")
    debates: int = Field(description="Finished debates")
    claims: int = Field(description="Checked claims")
    refuted: int = Field(description="Claims the fact-checker first called false")
    unverifiable: int = Field(description="Claims it could not decide")
    gave_up: int = Field(description="Unverifiable only because its model failed")
    retracted: int = Field(description="Refuted claims the player took back")
    overturned: int = Field(description="Refuted claims the player defended well")
    pro_wins: int = Field(description="Debates PRO won")
    con_wins: int = Field(description="Debates CON won")
    ties: int = Field(description="Debates nobody won")
    winner_changed: int = Field(
        description="Debates with another result than without the fact-checker"
    )
    winner_flipped: int = Field(
        description="Those of them where the other side won, so no tie was involved"
    )

    @property
    def refuted_share(self) -> float | None:
        """Refuted claims per checked claim; None without claims."""
        return self.refuted / self.claims if self.claims else None

    @property
    def retraction_rate(self) -> float | None:
        """Share of the refuted claims taken back; None when it can't happen."""
        if self.condition is not E7Condition.LIVE or not self.refuted:
            return None
        return self.retracted / self.refuted

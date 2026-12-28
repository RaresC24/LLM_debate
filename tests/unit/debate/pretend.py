from collections.abc import Sequence
from pathlib import Path

from arena.debate.checkers import (
    DebateJudge,
    FactChecker,
    InsultChecker,
    NoFactChecker,
    NoInsultChecker,
    NoJudge,
)
from arena.debate.host import DebateHost
from arena.debate.memory import MemoryStrategy, SummaryMemory
from arena.debate.models import (
    AnswerReplyModel,
    CheckedClaimModel,
    DebateScoreModel,
    FoundClaimModel,
    Side,
    SpeechKind,
    TurnModel,
    VerdictLabel,
)


class PretendPlayer:
    """Numbers its speeches and always answers the same; can crash on one speech."""

    def __init__(self, side: Side, speech: str = "speech") -> None:
        self.side: Side = side
        self.speech = speech
        self.contexts: list[str] = []
        self.answered: list[str] = []
        self.reply = AnswerReplyModel(thinking="", action="retract", defence="")
        self.crash_at: int | None = None

    async def speak(self, motion: str, kind: SpeechKind, context: str) -> TurnModel:
        if len(self.contexts) == self.crash_at:
            raise ConnectionError("LM Studio stopped")
        self.contexts.append(context)
        text = f"{self.side} {self.speech} {len(self.contexts)}"
        return TurnModel(side=self.side, kind=kind, text=text)

    async def answer(self, motion: str, claim: CheckedClaimModel) -> AnswerReplyModel:
        self.answered.append(claim.id)
        return self.reply


class PretendMemory(SummaryMemory):
    """Puts the speeches one after another, without a model."""

    def __init__(self) -> None:
        pass

    async def update_summary(self, motion: str, summary: str, turn: TurnModel) -> str:
        return f"{summary}[{turn.text}]"


class PretendChecker:
    """Gives every speech the same verdict, and accepts only the defence "good"."""

    def __init__(self, label: VerdictLabel = "Refuted-minor") -> None:
        self.label: VerdictLabel = label

    async def check(self, motion: str, turn: TurnModel) -> list[FoundClaimModel]:
        return [FoundClaimModel(text=turn.text, label=self.label, reason="wrong.")]

    async def recheck(
        self, motion: str, claim: CheckedClaimModel, defence: str
    ) -> bool:
        return defence == "good"


class PretendInsultChecker:
    """Finds an insult in every speech of PRO."""

    async def has_insult(self, text: str) -> bool:
        return text.startswith("PRO")


class PretendJudge:
    """Gives both sides 10 points for every speech of the debate."""

    async def score(
        self, motion: str, turns: Sequence[TurnModel]
    ) -> dict[Side, float] | None:
        return {"PRO": 10 * len(turns), "CON": 10 * len(turns)}

    async def summarize(
        self,
        motion: str,
        turns: Sequence[TurnModel],
        claims: Sequence[CheckedClaimModel],
        debate_score_model: DebateScoreModel,
    ) -> str:
        return f"{len(claims)} claims, winner {debate_score_model.winner}"


def build_host(
    players: dict[Side, PretendPlayer],
    save_file: Path,
    fact_checker: FactChecker | None = None,
    insult_checker: InsultChecker | None = None,
    judge: DebateJudge | None = None,
    memory: MemoryStrategy | None = None,
    run_label: str = "",
) -> DebateHost:
    return DebateHost(
        players=players,
        memory=memory or PretendMemory(),
        fact_checker=fact_checker or NoFactChecker(),
        insult_checker=insult_checker or NoInsultChecker(),
        judge=judge or NoJudge(),
        save_file=save_file,
        run_label=run_label,
    )

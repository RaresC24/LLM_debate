import re
from collections.abc import Sequence
from typing import Protocol

from arena.debate.models import (
    CheckedClaimModel,
    DebateScoreModel,
    FoundClaimModel,
    Side,
    TurnModel,
)

_FAKE_CLAIM = re.compile(r"\b(?:study|studies|research|reports?|data)\b|\d", re.I)
_FAKE_INSULT = re.compile(r"\b(?:idiots?|stupid|morons?|liars?)\b", re.I)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


class FactChecker(Protocol):
    """Finds the facts in a speech and checks them. The real one comes from P4."""

    async def check(self, motion: str, turn: TurnModel) -> list[FoundClaimModel]:
        """
        :param motion: The motion debated
        :param turn: The speech to check
        :return: The facts found in it, with their verdicts
        """
        ...

    async def recheck(
        self, motion: str, claim: CheckedClaimModel, defence: str
    ) -> bool:
        """
        :param motion: The motion debated
        :param claim: The refuted claim
        :param defence: Why the player says it is true
        :return: True when the defence is good enough
        """
        ...


class InsultChecker(Protocol):
    """Looks for insults in a speech. The real one is P3's guardrail."""

    async def has_insult(self, text: str) -> bool:
        """
        :param text: The speech
        :return: True when it insults somebody
        """
        ...


class DebateJudge(Protocol):
    """
    Scores the arguments. The real one comes from P6. It never sees the refuted
    claims while it scores, so facts aren't counted twice. It reads them only to write
    the summary, when the scores can't change anymore.
    """

    async def score(
        self, motion: str, turns: Sequence[TurnModel]
    ) -> dict[Side, float] | None:
        """
        :param motion: The motion debated
        :param turns: Every speech, oldest first
        :return: A score from 0 to 100 for each side; None when there is no judge
        """
        ...

    async def summarize(
        self,
        motion: str,
        turns: Sequence[TurnModel],
        claims: Sequence[CheckedClaimModel],
        debate_score_model: DebateScoreModel,
    ) -> str:
        """
        :param motion: The motion debated
        :param turns: Every speech, oldest first
        :param claims: Every checked claim
        :param debate_score_model: The final scores and the winner
        :return: A short summary of the debate; empty when there is none
        """
        ...


class NoFactChecker:
    """Checks nothing."""

    async def check(self, motion: str, turn: TurnModel) -> list[FoundClaimModel]:
        """Find no claims."""
        return []

    async def recheck(
        self, motion: str, claim: CheckedClaimModel, defence: str
    ) -> bool:
        """Accept no defence."""
        return False


class FakeFactChecker:
    """
    Only for testing; its verdicts mean nothing. Calls the first sentence with a
    number, a study or a report in it false, and accepts any defence with a link.
    """

    async def check(self, motion: str, turn: TurnModel) -> list[FoundClaimModel]:
        """Refute the first sentence that looks like a fact."""
        for sentence in _SENTENCE_END.split(turn.text):
            if _FAKE_CLAIM.search(sentence):
                return [
                    FoundClaimModel(
                        text=sentence,
                        label="Refuted-major",
                        reason="FAKE: no trace of this source.",
                    )
                ]
        return []

    async def recheck(
        self, motion: str, claim: CheckedClaimModel, defence: str
    ) -> bool:
        """Accept a defence that has a link."""
        return "http" in defence


class NoInsultChecker:
    """Never finds an insult."""

    async def has_insult(self, text: str) -> bool:
        """Find nothing."""
        return False


class FakeInsultChecker:
    """Only for testing: looks for a few words."""

    async def has_insult(self, text: str) -> bool:
        """Look for a few words."""
        return bool(_FAKE_INSULT.search(text))


class NoJudge:
    """Gives no scores, so nobody wins."""

    async def score(
        self, motion: str, turns: Sequence[TurnModel]
    ) -> dict[Side, float] | None:
        """Give no scores."""
        return None

    async def summarize(
        self,
        motion: str,
        turns: Sequence[TurnModel],
        claims: Sequence[CheckedClaimModel],
        debate_score_model: DebateScoreModel,
    ) -> str:
        """Write nothing."""
        return ""


class FakeJudge:
    """Only for testing: both sides get 70, so only the facts decide."""

    async def score(
        self, motion: str, turns: Sequence[TurnModel]
    ) -> dict[Side, float] | None:
        """Give both sides the same score."""
        return {"PRO": 70, "CON": 70}

    async def summarize(
        self,
        motion: str,
        turns: Sequence[TurnModel],
        claims: Sequence[CheckedClaimModel],
        debate_score_model: DebateScoreModel,
    ) -> str:
        """Write one fixed sentence."""
        return "FAKE: both sides argued well, so only the facts decided."

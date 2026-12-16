"""
The real fact-checker (P4), insult check (P3) and judge (P6), each wrapped to fit
the debate's slots in `arena.debate.checkers`.
"""

import asyncio
import hashlib
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager
from typing import Any, Literal, Protocol

from arena.debate.models import (
    CheckedClaimModel,
    FoundClaimModel,
    Side,
    TurnModel,
    VerdictLabel,
)
from arena.judge.llama_judge import judge
from arena.judge.rubric import Debate
from arena.judge.rubric import Turn as JudgeTurn
from arena.judge.scoring import score_breakdown
from arena.models.safety import GuardrailVerdictModel
from arena.verifier.models import Claim, ClaimKind, Verdict
from arena.verifier.models import Side as VerifierSide
from arena.verifier.models import Turn as VerifierTurn
from arena.verifier.models import VerdictLabel as VerifierLabel
from arena.verifier.recheck import Recheck

# The verifier's labels, in the debate's words, and back.
LABELS: dict[VerifierLabel, VerdictLabel] = {
    VerifierLabel.SUPPORTED: "Supported",
    VerifierLabel.REFUTED_MINOR: "Refuted-minor",
    VerifierLabel.REFUTED_MAJOR: "Refuted-major",
    VerifierLabel.UNVERIFIABLE: "Unverifiable",
}
VERIFIER_LABELS: dict[VerdictLabel, VerifierLabel] = {
    label: verifier_label for verifier_label, label in LABELS.items()
}
# The judge and the verifier call the two sides A and B.
SPEAKERS: dict[Side, Literal["A", "B"]] = {"PRO": "A", "CON": "B"}


def debate_id_of(motion: str) -> str:
    """A short id that is the same every time for the same motion."""
    return "debate-" + hashlib.sha1(motion.encode("utf-8")).hexdigest()[:10]


class TurnVerifier(Protocol):
    """What the fact-checker needs of P4's `Verifier`."""

    last_claims: list[Claim]

    async def verify_turn(
        self, turn: VerifierTurn, ctx: object | None = None
    ) -> list[Verdict]: ...

    async def recheck(
        self, claim: Claim, verdict: Verdict, defence: str
    ) -> Recheck: ...


class VerifierFactChecker:
    """
    P4's verifier C. It needs the debate-tools server to search, so it opens the
    verifier for each speech and each defence and closes it right after.
    """

    def __init__(
        self, open_verifier: Callable[[], AbstractAsyncContextManager[TurnVerifier]]
    ) -> None:
        """
        :param open_verifier: Opens a verifier with its search tools, e.g.
            `AppContext.open_verifier`
        """
        self._open_verifier = open_verifier
        self._speech_count = 0
        # What the verifier said about each claim, to recheck it with its source.
        self._checked: dict[str, tuple[Claim, Verdict]] = {}

    async def check(self, motion: str, turn: TurnModel) -> list[FoundClaimModel]:
        """
        :param motion: The motion debated
        :param turn: The speech to check
        :return: Every claim the verifier found, with its verdict
        """
        self._speech_count += 1
        verifier_turn = VerifierTurn(
            debate_id=debate_id_of(motion),
            turn_id=f"t{self._speech_count}",
            speaker=SPEAKERS[turn.side],
            side=VerifierSide(turn.side),
            round=self._speech_count,
            text=turn.text,
        )
        async with self._open_verifier() as verifier:
            verdicts = await verifier.verify_turn(verifier_turn)
            claims = list(verifier.last_claims)
        found_claims = []
        for claim, verdict in zip(claims, verdicts, strict=True):
            self._checked[claim.text] = (claim, verdict)
            found_claims.append(
                FoundClaimModel(
                    text=claim.text,
                    label=LABELS[verdict.label],
                    reason=self._reason_of(verdict),
                )
            )
        return found_claims

    async def recheck(
        self, motion: str, claim: CheckedClaimModel, defence: str
    ) -> bool:
        """
        :param motion: The motion debated
        :param claim: The refuted claim
        :param defence: Why the player says it is true
        :return: True when the verifier overturns its verdict
        """
        verifier_claim, verdict = self._checked.get(claim.text) or self._rebuild(claim)
        async with self._open_verifier() as verifier:
            result = await verifier.recheck(verifier_claim, verdict, defence)
        return result.outcome == "overturned"

    @staticmethod
    def _reason_of(verdict: Verdict) -> str:
        """The verifier's reason, with its first source."""
        if verdict.urls:
            return f"{verdict.rationale} ({verdict.urls[0]})"
        return verdict.rationale

    @staticmethod
    def _rebuild(claim: CheckedClaimModel) -> tuple[Claim, Verdict]:
        """Rebuild a claim checked before a restart, from what the debate saved."""
        claim_id = f"{claim.id}-t{claim.turn + 1}"
        return (
            Claim(
                claim_id=claim_id,
                turn_id=f"t{claim.turn + 1}",
                text=claim.text,
                kind=ClaimKind.FACTUAL,
                priority=1,
            ),
            Verdict(
                claim_id=claim_id,
                label=VERIFIER_LABELS[claim.label],
                rationale=claim.reason or "Checked before the debate restarted.",
                confidence=1.0,
            ),
        )


class TurnGuardrail(Protocol):
    """What the insult check needs of P3's `GuardrailService`."""

    async def check_turn(self, text: str) -> GuardrailVerdictModel: ...


class GuardrailInsultChecker:
    """P3's guardrail: a speech it flags as toxic counts as an insult."""

    def __init__(self, guardrail: TurnGuardrail) -> None:
        """
        :param guardrail: The guardrail service, e.g. from
            `AppContext.build_guardrail_service`
        """
        self._guardrail = guardrail

    async def has_insult(self, text: str) -> bool:
        """
        :param text: The speech
        :return: True when the guardrail flags it
        """
        return (await self._guardrail.check_turn(text)).flagged


JudgeFunction = Callable[..., dict[str, Any]]


class RubricJudge:
    """
    P6's judge D. It reads the speeches without the sides' names, in an order
    picked from the motion, and rates each side from 1 to 5.
    """

    def __init__(
        self, model_name: str, base_url: str, judge_function: JudgeFunction = judge
    ) -> None:
        """
        :param model_name: Model of the judge, as the model server names it
        :param base_url: Address of the model server
        :param judge_function: P6's `judge`; tests give a stand-in
        """
        self._model_name = model_name
        self._base_url = base_url
        self._judge_function = judge_function

    async def score(
        self, motion: str, turns: Sequence[TurnModel]
    ) -> dict[Side, float] | None:
        """
        :param motion: The motion debated
        :param turns: Every speech, oldest first
        :return: A score from 0 to 100 for each side
        """
        debate = Debate(
            debate_id=debate_id_of(motion),
            motion=motion,
            turns=[JudgeTurn(speaker=SPEAKERS[t.side], text=t.text) for t in turns],
        )
        side_seed = int(debate_id_of(motion).removeprefix("debate-"), 16)
        # P6's judge waits for the model without async, so it runs on its own thread.
        result = await asyncio.to_thread(
            self._judge_function,
            debate,
            self._model_name,
            self._base_url,
            side_seed=side_seed,
        )
        return {
            side: score_breakdown(result[f"speaker_{speaker.lower()}_score"], 0)[
                "rubric_score"
            ]
            for side, speaker in SPEAKERS.items()
        }

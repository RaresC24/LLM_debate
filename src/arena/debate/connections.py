"""
The real fact-checker (P4), insult check (P3) and judge (P6), each wrapped to fit
the debate's slots in `arena.debate.checkers`.
"""

import asyncio
import hashlib
import re
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager
from typing import Any, Literal, Protocol, TypeVar

from arena.config.logging import get_logger
from arena.debate.models import (
    CheckedClaimModel,
    DebateScoreModel,
    FoundClaimModel,
    Side,
    TurnModel,
    VerdictLabel,
)
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.judge.llama_judge import complete, judge, summarize_debate
from arena.judge.rubric import Debate, render_debate
from arena.judge.rubric import Turn as JudgeTurn
from arena.judge.scoring import score_breakdown
from arena.models.safety import GuardrailVerdictModel
from arena.verifier.models import Claim, ClaimKind, Verdict
from arena.verifier.models import Side as VerifierSide
from arena.verifier.models import Turn as VerifierTurn
from arena.verifier.models import VerdictLabel as VerifierLabel
from arena.verifier.recheck import Recheck

logger = get_logger(__name__)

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

MAX_JUDGE_ATTEMPTS = 3
JUDGE_RETRY_PROMPT = (
    "Your last answer could not be used: {problem}. Answer again, with only the JSON "
    "that was asked for."
)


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
        self,
        open_verifier: Callable[[], AbstractAsyncContextManager[TurnVerifier]],
        run_label: str = "",
    ) -> None:
        """
        :param open_verifier: Opens a verifier with its search tools, e.g.
            `AppContext.open_verifier`
        :param run_label: Gives the verifier another debate id for each run of the
            same motion, so one run never reuses what another one found
        """
        self._open_verifier = open_verifier
        self._run_label = run_label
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
            debate_id=debate_id_of(self._run_label + motion),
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
                    # P4's agent uses confidence 0 only when it reached no verdict.
                    gave_up=verdict.confidence == 0,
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


# Sends one request to the judge's model: model, address, answer format, messages.
JudgeClient = Callable[[str, str, Any, list[dict[str, str]]], str]
AnswerT = TypeVar("AnswerT")


class RubricJudge:
    """
    P6's judge D. It reads the speeches without the sides' names, in an order
    picked from the motion, and rates each side from 1 to 5. Then it sums up the
    debate. An answer that can't be used is asked for again.
    """

    def __init__(
        self,
        model_name: str,
        base_url: str,
        write_summary: bool = True,
        client: JudgeClient = complete,
    ) -> None:
        """
        :param model_name: Model of the judge, as the model server names it
        :param base_url: Address of the model server
        :param write_summary: Also sum up the debate, which is one more model call
        :param client: Sends the requests; tests give a stand-in
        """
        self._model_name = model_name
        self._base_url = base_url
        self._write_summary = write_summary
        self._client = client

    async def score(
        self, motion: str, turns: Sequence[TurnModel]
    ) -> dict[Side, float] | None:
        """
        :param motion: The motion debated
        :param turns: Every speech, oldest first
        :return: A score from 0 to 100 for each side
        :raises AppException: LLM_OUTPUT_INVALID when no attempt gives usable scores;
            another code when the model server fails
        """
        debate = self._build_debate(motion, turns)
        side_seed = int(debate.debate_id.removeprefix("debate-"), 16)
        result = await self._ask(
            lambda client: judge(
                debate,
                self._model_name,
                self._base_url,
                client=client,
                side_seed=side_seed,
            )
        )
        return {
            side: score_breakdown(result[f"speaker_{speaker.lower()}_score"], 0)[
                "rubric_score"
            ]
            for side, speaker in SPEAKERS.items()
        }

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
        :param claims: Every checked claim; the refuted ones are given to the judge
        :param debate_score_model: The final scores and the winner
        :return: The summary; empty when it is turned off or no attempt gives one,
            because a finished debate shouldn't fail on it
        :raises AppException: when the model server fails
        """
        if not self._write_summary:
            return ""
        transcript, _ = render_debate(self._build_debate(motion, turns))
        ledger = [
            {
                "speaker": f"Speaker {SPEAKERS[claim.side]}",
                "claim": claim.text,
                "verdict": claim.label,
                "reason": claim.reason,
                "what happened": claim.status,
            }
            for claim in claims
            if claim.is_refuted
        ]
        final = debate_score_model.final or {}
        scores: dict[str, Any] = {
            f"Speaker {speaker} final score": final.get(side)
            for side, speaker in SPEAKERS.items()
        }
        winner = debate_score_model.winner
        scores["winner"] = (
            f"Speaker {SPEAKERS[winner]}" if winner in ("PRO", "CON") else winner
        )
        try:
            summary = await self._ask(
                lambda client: summarize_debate(
                    transcript,
                    scores,
                    ledger,
                    self._model_name,
                    self._base_url,
                    client,
                )
            )
        except AppException as app_exception:
            if app_exception.error_code is not AppErrorCode.LLM_OUTPUT_INVALID:
                raise
            logger.warning("The judge gave no usable summary; the debate has none")
            return ""
        # The judge knows the sides only as A and B; the audience knows them by name.
        for side, speaker in SPEAKERS.items():
            summary = re.sub(rf"\bspeaker[ _]{speaker}\b", side, summary, flags=re.I)
        return summary

    @staticmethod
    def _build_debate(motion: str, turns: Sequence[TurnModel]) -> Debate:
        """Build the debate the way P6's judge reads it."""
        return Debate(
            debate_id=debate_id_of(motion),
            motion=motion,
            turns=[JudgeTurn(speaker=SPEAKERS[t.side], text=t.text) for t in turns],
        )

    async def _ask(self, request: Callable[[JudgeClient], AnswerT]) -> AnswerT:
        """
        Run one of P6's requests, again when the answer has the wrong shape.

        The judge's temperature is 0, so the same question gets the same bad answer.
        That is why a new attempt also tells the model what was wrong.

        :raises AppException: LLM_OUTPUT_INVALID when no attempt is usable; another
            code when the model server fails
        """
        problem = ""

        def client(
            model: str,
            base_url: str,
            answer_format: Any,
            messages: list[dict[str, str]],
        ) -> str:
            if problem:
                retry_prompt = JUDGE_RETRY_PROMPT.format(problem=problem)
                messages = [*messages, {"role": "user", "content": retry_prompt}]
            return self._client(model, base_url, answer_format, messages)

        for attempt in range(1, MAX_JUDGE_ATTEMPTS + 1):
            try:
                # P6's code waits for the model without async, so it gets a thread.
                return await asyncio.to_thread(request, client)
            except AppException as app_exception:
                if app_exception.error_code is not AppErrorCode.LLM_OUTPUT_INVALID:
                    raise
                problem = "it was empty"
            except ValueError as error:  # also bad JSON, and pydantic's errors
                problem = str(error)[:300]
            logger.warning(
                "The judge's answer can't be used, attempt {} of {}",
                attempt,
                MAX_JUDGE_ATTEMPTS,
            )
        raise AppException(
            AppErrorCode.LLM_OUTPUT_INVALID, details=[{"model": self._model_name}]
        )

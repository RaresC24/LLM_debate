from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import MagicMock

import pytest

from arena.app_context import AppContext
from arena.config.settings import AppSettings
from arena.debate.checkers import FakeFactChecker, FakeInsultChecker, FakeJudge
from arena.debate.connections import (
    GuardrailInsultChecker,
    RubricJudge,
    VerifierFactChecker,
    debate_id_of,
)
from arena.debate.models import CheckedClaimModel, TurnModel
from arena.judge.rubric import Debate
from arena.models.safety import GuardrailBackend, GuardrailVerdictModel
from arena.verifier.models import Claim, ClaimKind, Verdict, VerdictLabel
from arena.verifier.models import Turn as VerifierTurn
from arena.verifier.recheck import Recheck

MOTION = "Ban cars."
SPEECH = TurnModel(side="CON", kind="opening", text="Cars cause 90% of smog.")


def make_claim(text: str, claim_id: str = "t1-c1") -> Claim:
    return Claim(
        claim_id=claim_id,
        turn_id="t1",
        text=text,
        kind=ClaimKind.FACTUAL,
        priority=1,
        named_source="a 2023 MIT study",
    )


def make_verdict(label: VerdictLabel, urls: list[str] | None = None) -> Verdict:
    return Verdict(
        claim_id="t1-c1",
        label=label,
        urls=urls or [],
        rationale="The source says 30%.",
        confidence=0.9,
    )


class PretendVerifier:
    """Gives fixed verdicts, and remembers what it was asked."""

    def __init__(self, verdicts: list[Verdict], outcome: str = "upheld") -> None:
        self.verdicts = verdicts
        self.outcome = outcome
        self.last_claims: list[Claim] = []
        self.turns: list[VerifierTurn] = []
        self.rechecks: list[tuple[Claim, Verdict, str]] = []

    async def verify_turn(
        self, turn: VerifierTurn, ctx: object | None = None
    ) -> list[Verdict]:
        self.turns.append(turn)
        self.last_claims = [
            make_claim(f"claim {number}") for number in range(len(self.verdicts))
        ]
        return self.verdicts

    async def recheck(self, claim: Claim, verdict: Verdict, defence: str) -> Recheck:
        self.rechecks.append((claim, verdict, defence))
        return Recheck(claim.claim_id, self.outcome, verdict, verdict, None, "")


def build_fact_checker(verifier: PretendVerifier) -> VerifierFactChecker:
    @asynccontextmanager
    async def open_verifier() -> AsyncIterator[PretendVerifier]:
        yield verifier

    return VerifierFactChecker(open_verifier)


class TestVerifierFactChecker:
    @pytest.mark.asyncio
    async def test_check_gives_each_claim_in_the_debates_words(self) -> None:
        verifier = PretendVerifier(
            [
                make_verdict(VerdictLabel.REFUTED_MAJOR, ["https://a.org"]),
                make_verdict(VerdictLabel.SUPPORTED),
            ]
        )

        found = await build_fact_checker(verifier).check(MOTION, SPEECH)

        assert [(claim.text, claim.label) for claim in found] == [
            ("claim 0", "Refuted-major"),
            ("claim 1", "Supported"),
        ]
        assert found[0].reason == "The source says 30%. (https://a.org)"
        assert found[1].reason == "The source says 30%."
        sent_turn = verifier.turns[0]
        assert (sent_turn.speaker, sent_turn.side, sent_turn.text) == (
            "B",
            "CON",
            SPEECH.text,
        )
        assert sent_turn.debate_id == debate_id_of(MOTION)

    @pytest.mark.asyncio
    async def test_each_speech_gets_its_own_turn_id(self) -> None:
        verifier = PretendVerifier([])
        fact_checker = build_fact_checker(verifier)

        await fact_checker.check(MOTION, SPEECH)
        await fact_checker.check(MOTION, SPEECH)

        assert [turn.turn_id for turn in verifier.turns] == ["t1", "t2"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("outcome", "accepted"), [("overturned", True), ("upheld", False)]
    )
    async def test_recheck_sends_the_claim_as_the_verifier_found_it(
        self, outcome: str, accepted: bool
    ) -> None:
        verdict = make_verdict(VerdictLabel.REFUTED_MAJOR)
        verifier = PretendVerifier([verdict], outcome)
        fact_checker = build_fact_checker(verifier)
        await fact_checker.check(MOTION, SPEECH)
        checked = CheckedClaimModel(
            text="claim 0",
            label="Refuted-major",
            id="c1",
            turn=0,
            side="CON",
            status="open",
        )

        is_accepted = await fact_checker.recheck(MOTION, checked, "See the MIT page.")

        assert is_accepted is accepted
        claim, sent_verdict, defence = verifier.rechecks[0]
        assert claim.named_source == "a 2023 MIT study"
        assert sent_verdict == verdict
        assert defence == "See the MIT page."

    @pytest.mark.asyncio
    async def test_recheck_rebuilds_a_claim_checked_before_a_restart(self) -> None:
        verifier = PretendVerifier([])
        checked = CheckedClaimModel(
            text="Cars cause 90% of smog.",
            label="Refuted-minor",
            reason="It is 30%.",
            id="c2",
            turn=3,
            side="CON",
            status="open",
        )

        await build_fact_checker(verifier).recheck(MOTION, checked, "I was right.")

        claim, verdict, _ = verifier.rechecks[0]
        assert (claim.claim_id, claim.turn_id, claim.text) == (
            "c2-t4",
            "t4",
            "Cars cause 90% of smog.",
        )
        assert (verdict.label, verdict.rationale) == (
            VerdictLabel.REFUTED_MINOR,
            "It is 30%.",
        )


class PretendGuardrail:
    def __init__(self, flagged: bool) -> None:
        self.flagged = flagged

    async def check_turn(self, text: str) -> GuardrailVerdictModel:
        return GuardrailVerdictModel(
            flagged=self.flagged,
            score=None,
            categories=[],
            backend=GuardrailBackend.FAKE,
            conduct_penalty_points=2 if self.flagged else 0,
        )


class TestGuardrailInsultChecker:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("flagged", [True, False])
    async def test_an_insult_is_what_the_guardrail_flags(self, flagged: bool) -> None:
        insult_checker = GuardrailInsultChecker(PretendGuardrail(flagged))

        assert await insult_checker.has_insult("You fool.") is flagged


class TestRubricJudge:
    @pytest.mark.asyncio
    async def test_score_turns_the_ratings_into_scores_out_of_100(self) -> None:
        calls: list[tuple[Debate, str, str, dict[str, Any]]] = []

        def pretend_judge(
            debate: Debate, model: str, base_url: str, **options: Any
        ) -> dict[str, Any]:
            calls.append((debate, model, base_url, options))
            return {"speaker_a_score": 5, "speaker_b_score": 2}

        judge = RubricJudge("judge-model", "http://localhost:1234/v1", pretend_judge)
        turns = [
            TurnModel(side="PRO", kind="opening", text="Yes."),
            TurnModel(side="CON", kind="opening", text="No."),
        ]

        scores = await judge.score(MOTION, turns)

        assert scores == {"PRO": 100, "CON": 25}
        debate, model, base_url, options = calls[0]
        assert [(turn.speaker, turn.text) for turn in debate.turns] == [
            ("A", "Yes."),
            ("B", "No."),
        ]
        assert debate.motion == MOTION
        assert (model, base_url) == ("judge-model", "http://localhost:1234/v1")
        assert isinstance(options["side_seed"], int)


class TestBuildDebateHost:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("use_fakes", "class_names"),
        [
            (True, (FakeFactChecker, FakeInsultChecker, FakeJudge)),
            (False, (VerifierFactChecker, GuardrailInsultChecker, RubricJudge)),
        ],
    )
    async def test_the_host_gets_the_real_parts_unless_fakes_are_asked(
        self, use_fakes: bool, class_names: tuple[type, type, type]
    ) -> None:
        app_context = AppContext(AppSettings(), *(MagicMock() for _ in range(11)))

        host = app_context.build_debate_host(use_fakes=use_fakes)

        parts = (host._fact_checker, host._insult_checker, host._judge)
        assert tuple(type(part) for part in parts) == class_names

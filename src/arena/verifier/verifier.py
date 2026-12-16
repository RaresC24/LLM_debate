from __future__ import annotations

from typing import Protocol

from arena.verifier.agent import AgentRun, ClaimAgent
from arena.verifier.baseline import RegexClaimExtractor
from arena.verifier.claims import ClaimExtractor
from arena.verifier.extract import LLMClaimExtractor
from arena.verifier.feedback import Correction, corrections
from arena.verifier.llm import ChatBackend
from arena.verifier.models import Claim, Turn, Verdict
from arena.verifier.recheck import Recheck, recheck
from arena.verifier.tools import MAX_TOOL_CALLS, ToolBox
from arena.verifier.voting import SAMPLES


class ClaimChecker(Protocol):
    """Anything that checks one claim: the agent, the fixed pipeline, the NLI
    baseline, a fake."""

    async def check(self, claim: Claim) -> AgentRun: ...


class Verifier:
    """Finds the claims in a turn and checks each one; writes the corrections;
    rechecks a defence."""

    def __init__(self, extractor: ClaimExtractor, checker: ClaimChecker):
        self.extractor = extractor
        self.checker = checker
        self.last_turn: Turn | None = None
        self.last_claims: list[
            Claim
        ] = []  # the last turn's claims and checks, for traces
        self.last_runs: list[AgentRun] = []
        self.rechecks: dict[str, Recheck] = {}  # claim_id -> its one recheck

    async def verify_turn(self, turn: Turn, ctx: object | None = None) -> list[Verdict]:
        """One Verdict per claim, in the claims' order (most checkable first). `ctx`
        is the orchestrator's context; commit 0 defines it, and nothing uses it
        yet."""
        self.last_turn = turn
        self.last_claims = await self.extractor.extract(turn)
        self.last_runs = [await self.checker.check(claim) for claim in self.last_claims]
        return [run.verdict for run in self.last_runs]

    def feedback(self) -> list[Correction]:
        """The corrections for the last turn's refuted claims, to show both debaters."""
        if self.last_turn is None:
            return []
        return corrections(
            self.last_turn, self.last_claims, [r.verdict for r in self.last_runs]
        )

    async def recheck(self, claim: Claim, verdict: Verdict, defence: str) -> Recheck:
        """Recheck a refuted claim against the debater's defence. A claim may be
        defended once (team plan): a second defence gets the first answer back."""
        if claim.claim_id in self.rechecks:
            return self.rechecks[claim.claim_id]
        if not isinstance(self.checker, ClaimAgent):
            raise TypeError("rechecking a defence needs the agent as the claim checker")
        result = await recheck(self.checker, claim, verdict, defence)
        if result.outcome != "not_refuted":
            self.rechecks[claim.claim_id] = result
        return result


def make_verifier(
    backend: ChatBackend,
    tools: ToolBox,
    think: bool = False,
    max_calls: int = MAX_TOOL_CALLS,
    samples: int = SAMPLES,
) -> Verifier:
    """The standard set-up: the LLM extractor (falling back to the regex baseline)
    and the agent, sharing one model."""
    extractor = LLMClaimExtractor(backend, think=think, fallback=RegexClaimExtractor())
    return Verifier(
        extractor,
        ClaimAgent(backend, tools, max_calls=max_calls, think=think, samples=samples),
    )

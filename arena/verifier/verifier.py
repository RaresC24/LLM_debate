

from __future__ import annotations

from typing import Protocol

from arena.core.llm import ChatBackend
from arena.core.schemas import Claim, Turn, Verdict
from arena.verifier.agent import AgentRun, ClaimAgent
from arena.verifier.baseline import RegexClaimExtractor
from arena.verifier.claims import ClaimExtractor
from arena.verifier.extract import LLMClaimExtractor
from arena.verifier.tools import MAX_TOOL_CALLS, ToolBox
from arena.verifier.voting import SAMPLES


class ClaimChecker(Protocol):
    """Anything that checks one claim: the agent, the fixed pipeline, the NLI baseline, a fake."""

    def check(self, claim: Claim) -> AgentRun: ...


class Verifier:
    """Finds the claims in a turn and checks each one."""

    def __init__(self, extractor: ClaimExtractor, checker: ClaimChecker):
        self.extractor = extractor
        self.checker = checker
        self.last_claims: list[Claim] = []   # the last turn's claims and checks, for traces
        self.last_runs: list[AgentRun] = []

    def verify_turn(self, turn: Turn, ctx: object | None = None) -> list[Verdict]:
        """One Verdict per claim, in the claims' order (most checkable first). `ctx` is the
        orchestrator's context; commit 0 defines it, and nothing uses it yet."""
        self.last_claims = self.extractor.extract(turn)
        self.last_runs = [self.checker.check(claim) for claim in self.last_claims]
        return [run.verdict for run in self.last_runs]


def make_verifier(backend: ChatBackend, tools: ToolBox, think: bool = False,
                  max_calls: int = MAX_TOOL_CALLS, samples: int = SAMPLES) -> Verifier:
    """The standard set-up: the LLM extractor (falling back to the regex baseline) and the agent,
    sharing one model."""
    extractor = LLMClaimExtractor(backend, think=think, fallback=RegexClaimExtractor())
    return Verifier(extractor, ClaimAgent(backend, tools, max_calls=max_calls, think=think,
                                          samples=samples))

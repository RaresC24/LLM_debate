"""P4 · Verifier agent C: finds the claims in each debate turn and fact-checks them.

The names below load on first use, so importing the package (for its settings,
say) doesn't load LangGraph or the NLI model."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from arena.verifier.agent import AgentRun, ClaimAgent
    from arena.verifier.baseline import RegexClaimExtractor
    from arena.verifier.claims import (
        MAX_CLAIMS,
        ClaimExtractor,
        RawClaim,
        select_claims,
    )
    from arena.verifier.extract import LLMClaimExtractor
    from arena.verifier.fixed import FixedPipeline
    from arena.verifier.nli import DebertaNLI, NLIBaseline, NLIScores
    from arena.verifier.verifier import ClaimChecker, Verifier, make_verifier

_WHERE = {
    "AgentRun": "agent",
    "ClaimAgent": "agent",
    "RegexClaimExtractor": "baseline",
    "MAX_CLAIMS": "claims",
    "ClaimExtractor": "claims",
    "RawClaim": "claims",
    "select_claims": "claims",
    "LLMClaimExtractor": "extract",
    "FixedPipeline": "fixed",
    "DebertaNLI": "nli",
    "NLIBaseline": "nli",
    "NLIScores": "nli",
    "ClaimChecker": "verifier",
    "Verifier": "verifier",
    "make_verifier": "verifier",
}

__all__ = [
    "MAX_CLAIMS",
    "AgentRun",
    "ClaimAgent",
    "ClaimChecker",
    "ClaimExtractor",
    "DebertaNLI",
    "FixedPipeline",
    "LLMClaimExtractor",
    "NLIBaseline",
    "NLIScores",
    "RawClaim",
    "RegexClaimExtractor",
    "Verifier",
    "make_verifier",
    "select_claims",
]


def __getattr__(name: str) -> Any:
    if name not in _WHERE:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"arena.verifier.{_WHERE[name]}"), name)

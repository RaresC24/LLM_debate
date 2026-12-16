from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from arena.verifier.models import Claim, Verdict, VerdictLabel

if TYPE_CHECKING:
    from arena.verifier.agent import AgentRun, ClaimAgent

REFUTED = (VerdictLabel.REFUTED_MINOR, VerdictLabel.REFUTED_MAJOR)
_URL = re.compile(r"https?://[^\s\"'<>()\[\]]+")


def urls_in(text: str) -> list[str]:
    """The web addresses in a debater's text, without trailing punctuation."""
    return list(dict.fromkeys(u.rstrip(".,;:!?") for u in _URL.findall(text)))


@dataclass
class Recheck:
    """The result of rechecking a refuted claim against the debater's defence.
    outcome: "overturned" (the penalty is removed), "upheld" (the refutation
    stands), or "not_refuted" (there was nothing to defend). `verdict` is the
    verdict that now stands."""

    claim_id: str
    outcome: str
    verdict: Verdict
    previous: Verdict
    run: AgentRun | None
    message: str


def by_source_rule(claim: Claim, verdict: Verdict) -> bool:
    """A refutation from the fabricated-source rule: refuted_major with nothing
    quoted, for a claim that names a source. Every other refutation must quote
    evidence (commit 4)."""
    return (
        verdict.label is VerdictLabel.REFUTED_MAJOR
        and not verdict.quotes
        and bool(claim.named_source)
    )


async def recheck(
    agent: ClaimAgent, claim: Claim, verdict: Verdict, defence: str
) -> Recheck:
    """Team plan: "C re-checks the defence. If the defence holds, the claim is
    overturned and the penalty disappears." The claim is checked again with the
    defence in view. It is overturned if it now comes out supported, or, for a
    fabricated-source refutation, if the source was found (the claim then stops
    being refuted). Otherwise the refutation stands."""
    if verdict.label not in REFUTED:
        return Recheck(
            claim.claim_id,
            "not_refuted",
            verdict,
            verdict,
            None,
            f"{claim.claim_id} was not refuted, so there is nothing to defend.",
        )
    run = await agent.check(claim, defence=defence)
    new = run.verdict
    source_found = (
        by_source_rule(claim, verdict) and new.label is VerdictLabel.UNVERIFIABLE
    )
    if new.label is VerdictLabel.SUPPORTED or source_found:
        why = "the source was found" if source_found else "the evidence now supports it"
        message = (
            f"Recheck of {claim.claim_id}: the defence holds ({why}), so "
            f'"{claim.text}" '
            f"is no longer refuted and the penalty is removed."
        )
        return Recheck(claim.claim_id, "overturned", new, verdict, run, message)
    message = (
        f'Recheck of {claim.claim_id}: the defence does not hold, so "{claim.text}" '
        f"stays {verdict.label.value.replace('_', ' ')}."
    )
    return Recheck(claim.claim_id, "upheld", verdict, verdict, run, message)

from __future__ import annotations

from dataclasses import dataclass

from arena.verifier.models import Claim, Turn, Verdict, VerdictLabel

REFUTED = (VerdictLabel.REFUTED_MINOR, VerdictLabel.REFUTED_MAJOR)
MAX_QUOTE_CHARS = 200
_HOW_WRONG = {
    VerdictLabel.REFUTED_MAJOR: "wrong",
    VerdictLabel.REFUTED_MINOR: "partly wrong",
}


@dataclass(frozen=True)
class Correction:
    """The short correction shown to both debaters after a refuted claim (team plan,
    step [6]). `speaker` made the claim and must retract or defend it."""

    claim_id: str
    speaker: str
    label: VerdictLabel
    text: str


def correction(turn: Turn, claim: Claim, verdict: Verdict) -> Correction | None:
    """A correction for a refuted claim, or None: supported and unverifiable claims
    cost nothing, so there is nothing to correct. The text is built from the
    verdict, never written by a model, so it can only say what the evidence said."""
    if verdict.label not in REFUTED:
        return None
    who = f"Debater {turn.speaker}"
    said = f'{who} said: "{claim.text}"'
    if verdict.quotes:
        source = f" ({verdict.urls[0]})" if verdict.urls else ""
        text = (
            f"{said} This is {_HOW_WRONG[verdict.label]}. The evidence says: "
            f'"{_short(verdict.quotes[0])}"{source}. {who} must retract it (half the '
            f"penalty) or defend it once with new evidence."
        )
    else:  # the fabricated-source rule: there is no evidence to quote, by definition
        cited = claim.named_source or "the cited source"
        text = (
            f'{said} No trace of "{cited}" could be found, so the claim counts as '
            f"fabricated. {who} must retract it or provide the source."
        )
    return Correction(claim.claim_id, turn.speaker, verdict.label, text)


def corrections(
    turn: Turn, claims: list[Claim], verdicts: list[Verdict]
) -> list[Correction]:
    """The corrections for one turn's verdicts, in the claims' order."""
    by_id = {c.claim_id: c for c in claims}
    found = (
        correction(turn, by_id[v.claim_id], v) for v in verdicts if v.claim_id in by_id
    )
    return [c for c in found if c is not None]


def _short(text: str) -> str:
    return (
        text
        if len(text) <= MAX_QUOTE_CHARS
        else text[: MAX_QUOTE_CHARS - 1].rstrip() + "…"
    )

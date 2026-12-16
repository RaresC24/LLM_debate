from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from arena.verifier.claims import is_grounded
from arena.verifier.llm import ChatBackend, StructuredModel, StructuredOutputError
from arena.verifier.models import Claim, Verdict, VerdictLabel

if TYPE_CHECKING:
    from arena.verifier.agent import AgentRun

log = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).parent / "prompts" / "decompose_v1.md"
MAX_PARTS = 3
_JOINS = re.compile(r"\b(?:and|while|whereas|but|although|yet)\b|;", re.IGNORECASE)
# when parts disagree, the worst one decides: a claim holds only if every part holds
_WORST_FIRST = [
    VerdictLabel.REFUTED_MAJOR,
    VerdictLabel.REFUTED_MINOR,
    VerdictLabel.UNVERIFIABLE,
    VerdictLabel.SUPPORTED,
]


class Decomposition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    parts: list[str] = Field(min_length=1, max_length=MAX_PARTS)


def looks_compound(text: str) -> bool:
    """A cheap first filter: only a claim joined by "and", "while", "but", ... is
    worth asking the model to split. Most claims are single facts already (the
    extractor splits sentences)."""
    return bool(_JOINS.search(text))


class Decomposer:
    """R4: splits a compound claim ("X rose 20% while Y fell") into parts checked one
    by one."""

    def __init__(
        self,
        backend: ChatBackend,
        think: bool = False,
        max_retries: int = 2,
        prompt: str | None = None,
    ):
        self.model = StructuredModel(backend, Decomposition, max_retries=max_retries)
        self.think = think
        self.system_prompt = prompt or PROMPT_PATH.read_text(encoding="utf-8")

    async def split(self, claim: Claim) -> list[str]:
        """The claim's parts, or just the claim if it is one fact, if the model
        fails, or if a part says something the claim doesn't (checked like the
        extractor's grounding)."""
        if not looks_compound(claim.text):
            return [claim.text]
        user = f'Claim: "{claim.text}"\n{"/think" if self.think else "/no_think"}'
        try:
            out = await self.model.generate(
                [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user},
                ],
                think=self.think,
            )
        except StructuredOutputError as e:
            log.warning("could not split %s: %s", claim.claim_id, e)
            return [claim.text]
        parts = list(dict.fromkeys(p.strip() for p in out.parts if p.strip()))
        if len(parts) < 2 or not all(is_grounded(p, claim.text) for p in parts):
            return [claim.text]
        return parts


def combine(claim: Claim, parts: list[str], runs: list[AgentRun]) -> Verdict:
    """One verdict from the parts' verdicts. The claim holds only if every part does,
    so the worst part decides: any refuted_major part makes the claim
    refuted_major, and so on."""
    labels = [r.verdict.label for r in runs]
    label = next(x for x in _WORST_FIRST if x in labels)
    deciding = [r.verdict for r in runs if r.verdict.label is label]
    if (
        label is VerdictLabel.SUPPORTED
    ):  # every part had to hold: as sure as the least sure part
        confidence = min(v.confidence for v in deciding)
    else:  # one part is enough: as sure as the surest such part
        confidence = max(v.confidence for v in deciding)
    quotes = list(dict.fromkeys(q for v in deciding for q in v.quotes))
    urls = list(dict.fromkeys(u for v in deciding for u in v.urls))
    steps = "; ".join(
        f'[{n}] "{text}": {r.verdict.label.value}'
        for n, (text, r) in enumerate(zip(parts, runs, strict=True), start=1)
    )
    rationale = (
        f"Checked in {len(runs)} parts ({steps}). The claim holds only if every part "
        f"does. " + " ".join(v.rationale for v in deciding)
    )
    return Verdict(
        claim_id=claim.claim_id,
        label=label,
        quotes=quotes,
        urls=urls,
        rationale=rationale,
        confidence=confidence,
    )

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from arena.verifier.citations import cite
from arena.verifier.llm import ChatBackend, StructuredModel, StructuredOutputError
from arena.verifier.models import Claim, Evidence, Verdict, VerdictLabel
from arena.verifier.tools import render

log = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).parent / "prompts" / "vote_v1.md"
SAMPLES = 3  # team plan: "C reasons step by step three times and takes the majority"
TEMPERATURE = (
    0.7  # some randomness, so the samples can disagree; 0 would repeat one answer
)


class VoteAnswer(BaseModel):
    """One sample's answer. The reasoning comes first, so the model thinks before it
    labels."""

    model_config = ConfigDict(extra="forbid")
    reasoning: str = Field(min_length=1)
    label: VerdictLabel
    quotes: list[str] = Field(default_factory=list)
    rationale: str = Field(min_length=1)


def majority(labels: list[VerdictLabel]) -> tuple[VerdictLabel, int]:
    """The label more than half of the samples gave, and how many gave it. Without a
    majority (1-1-1) the claim is left unverifiable: a split vote is no ground to
    refute anyone."""
    label, count = Counter(labels).most_common(1)[0]
    if count * 2 > len(labels):
        return label, count
    return VerdictLabel.UNVERIFIABLE, labels.count(VerdictLabel.UNVERIFIABLE)


class SelfConsistency:
    """Asks for the verdict several times on the same evidence and takes the
    majority. The share of samples that agree is the confidence: 3 of 3 -> 1.0, 2
    of 3 -> 0.67."""

    def __init__(
        self,
        backend: ChatBackend,
        samples: int = SAMPLES,
        temperature: float = TEMPERATURE,
        think: bool = False,
        max_retries: int = 2,
        prompt: str | None = None,
    ):
        self.model = StructuredModel(backend, VoteAnswer, max_retries=max_retries)
        self.samples = samples
        self.temperature = temperature
        self.think = think
        self.system_prompt = prompt or PROMPT_PATH.read_text(encoding="utf-8")

    async def vote(
        self, claim: Claim, evidence: list[Evidence], first: Verdict | None = None
    ) -> tuple[Verdict, list[VerdictLabel]] | None:
        """The voted verdict and every sample's label, or None if no sample could be
        drawn. `first` is a verdict already given on this evidence (the agent's
        own); it counts as one sample, so only the rest are drawn."""
        evidence = list(
            {(e.quote, e.url): e for e in evidence}.values()
        )  # each passage once
        votes = [first] if first is not None else []
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self._question(claim, evidence)},
        ]
        for _ in range(self.samples - len(votes)):
            try:
                answer = await self.model.generate(
                    messages, temperature=self.temperature, think=self.think
                )
            except StructuredOutputError as e:
                log.warning("a vote for %s failed: %s", claim.claim_id, e)
                continue
            quotes, urls = cite(answer.quotes, evidence)
            label = (
                answer.label
                if quotes or answer.label is VerdictLabel.UNVERIFIABLE
                else VerdictLabel.UNVERIFIABLE
            )  # a refutation citing nothing counts as unsure
            votes.append(
                Verdict(
                    claim_id=claim.claim_id,
                    label=label,
                    quotes=quotes,
                    urls=urls,
                    rationale=answer.rationale,
                    confidence=1.0,
                )
            )
        if not votes:
            return None
        labels = [v.label for v in votes]
        label, count = majority(labels)
        winners = [v for v in votes if v.label is label]
        quotes = list(dict.fromkeys(q for v in winners for q in v.quotes))
        quotes, urls = cite(quotes, evidence)
        if winners:
            rationale = (
                f"{winners[0].rationale} ({count} of {len(votes)} samples agree.)"
            )
        else:
            rationale = (
                f"The samples disagreed ({', '.join(x.value for x in labels)}), so the "
                f"claim is left unverifiable."
            )
        verdict = Verdict(
            claim_id=claim.claim_id,
            label=label,
            quotes=quotes,
            urls=urls,
            rationale=rationale,
            confidence=round(count / len(votes), 2),
        )
        return verdict, labels

    def _question(self, claim: Claim, evidence: list[Evidence]) -> str:
        switch = "/think" if self.think else "/no_think"
        return f'Claim: "{claim.text}"\n\nEvidence:\n{render(evidence).text}\n{switch}'

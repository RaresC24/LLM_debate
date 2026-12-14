

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from arena.core.schemas import Claim, ClaimKind, Evidence, Verdict, VerdictLabel
from arena.verifier.agent import AgentRun
from arena.verifier.tools import ToolBox, ToolBudget

NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"


@dataclass(frozen=True)
class NLIScores:
    """How likely the passage is to support the claim (entailment), say nothing about it
    (neutral), or contradict it. The three add up to 1."""

    entailment: float
    neutral: float
    contradiction: float


class NLIScorer(Protocol):
    """Anything that scores a passage (premise) against a claim (hypothesis)."""

    def score(self, premise: str, hypothesis: str) -> NLIScores: ...


def scores_from_probs(probs: list[float], id2label: dict[int, str]) -> NLIScores:
    """Name the model's three outputs by the model's own label names, so a model that orders
    them differently still works."""
    named = {id2label[i].lower(): p for i, p in enumerate(probs)}
    return NLIScores(named["entailment"], named["neutral"], named["contradiction"])


class DebertaNLI:
    """The real scorer. The model loads on first use, so importing this file needs no PyTorch."""

    def __init__(self, model_name: str = NLI_MODEL):
        self.model_name = model_name
        self._tokenizer = None
        self._model = None

    def score(self, premise: str, hypothesis: str) -> NLIScores:
        import torch

        if self._model is None:
            self._load()
        inputs = self._tokenizer(premise, hypothesis, truncation=True, return_tensors="pt")
        with torch.no_grad():
            probs = torch.softmax(self._model(**inputs).logits[0], dim=-1).tolist()
        return scores_from_probs(probs, self._model.config.id2label)

    def _load(self) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model = model.float().eval()  # stored as float16; float32 is the safe choice on a CPU


class NLIBaseline:
    """Checks a claim with at most 2 searches and no language model."""

    def __init__(self, scorer: NLIScorer, tools: ToolBox, k: int = 3, threshold: float = 0.5,
                 local_tool: str = "retrieve_evidence", web_tool: str = "web_search"):
        self.scorer = scorer
        self.tools = tools
        self.k = k
        self.threshold = threshold
        self.local_tool, self.web_tool = local_tool, web_tool
        self.last_joint: NLIScores | None = None  # the last claim's scores, for traces
        self.last_scores: list[tuple[NLIScores, Evidence]] = []

    def check(self, claim: Claim) -> AgentRun:
        self.last_joint, self.last_scores = None, []
        if claim.kind is ClaimKind.PREDICTION:
            return AgentRun(_verdict(claim, VerdictLabel.UNVERIFIABLE,
                                     "A prediction about the future can't be checked yet.", 1.0))
        budget = ToolBudget(max_calls=2)
        evidence = self._search(self.local_tool, claim, budget)  # the fixed pipeline's searches
        if not evidence:
            evidence = self._search(self.web_tool, claim, budget)
        if not evidence:
            return AgentRun(_verdict(claim, VerdictLabel.UNVERIFIABLE,
                                     "No evidence was found for this claim.", 1.0),
                            list(budget.calls))

        joint = self.scorer.score(" ".join(e.quote for e in evidence), claim.text)
        self.last_joint = joint
        self.last_scores = [(self.scorer.score(e.quote, claim.text), e) for e in evidence]
        if joint.contradiction >= self.threshold and joint.contradiction >= joint.entailment:
            verdict = self._cited(claim, VerdictLabel.REFUTED_MAJOR, joint.contradiction,
                                  "contradiction", evidence)
        elif joint.entailment >= self.threshold:
            verdict = self._cited(claim, VerdictLabel.SUPPORTED, joint.entailment,
                                  "entailment", evidence)
        else:
            verdict = _verdict(claim, VerdictLabel.UNVERIFIABLE,
                               f"NLI: the evidence neither supports nor contradicts the claim "
                               f"(neutral p = {joint.neutral:.2f}).", joint.neutral)
        return AgentRun(verdict, list(budget.calls), evidence)

    def _search(self, tool: str, claim: Claim, budget: ToolBudget) -> list[Evidence]:
        return self.tools.call(tool, {"query": claim.text, "k": self.k}, budget).evidence

    def _cited(self, claim: Claim, label: VerdictLabel, p: float, direction: str,
               evidence: list[Evidence]) -> Verdict:
        """A verdict quoting the passage that, alone, points most strongly in `direction`."""
        _, passage = max(self.last_scores, key=lambda se: getattr(se[0], direction))
        n = evidence.index(passage) + 1
        verb = "supports" if direction == "entailment" else "contradicts"
        return Verdict(claim_id=claim.claim_id, label=label, quotes=[passage.quote],
                       urls=[passage.url], confidence=p,
                       rationale=f"NLI: the evidence {verb} the claim (p = {p:.2f}); "
                                 f"the clearest passage is [{n}].")


def _verdict(claim: Claim, label: VerdictLabel, rationale: str, confidence: float) -> Verdict:
    return Verdict(claim_id=claim.claim_id, label=label, rationale=rationale,
                   confidence=confidence)

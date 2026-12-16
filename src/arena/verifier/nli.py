from __future__ import annotations

import asyncio
from dataclasses import dataclass
from importlib import import_module
from typing import Any, Protocol

from arena.verifier.agent import AgentRun
from arena.verifier.fixed import fixed_evidence
from arena.verifier.models import Claim, ClaimKind, Evidence, Verdict, VerdictLabel
from arena.verifier.tools import ToolBox, ToolBudget

NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"


def _library(package: str) -> Any:
    """Import an optional model library (PyTorch, transformers) only when it's needed,
    as P2's retrieval does: they come with the `rag` extra."""
    try:
        return import_module(package)
    except ModuleNotFoundError as error:
        raise RuntimeError(
            f"the NLI baseline needs {package}: uv sync --locked --extra rag"
        ) from error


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
    """Name the model's three outputs by the model's own label names, so a model that
    orders them differently still works."""
    named = {id2label[i].lower(): p for i, p in enumerate(probs)}
    return NLIScores(named["entailment"], named["neutral"], named["contradiction"])


class DebertaNLI:
    """The real scorer. The model loads on first use, so importing this file needs no
    PyTorch."""

    def __init__(self, model_name: str = NLI_MODEL):
        self.model_name = model_name
        self._tokenizer: Any = None
        self._model: Any = None

    def score(self, premise: str, hypothesis: str) -> NLIScores:
        torch = _library("torch")
        tokenizer, model = self._loaded()
        inputs = tokenizer(premise, hypothesis, truncation=True, return_tensors="pt")
        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits[0], dim=-1).tolist()
        return scores_from_probs(probs, model.config.id2label)

    def _loaded(self) -> tuple[Any, Any]:
        """The tokenizer and the model, loaded on the first call."""
        if self._model is None:
            transformers = _library("transformers")
            self._tokenizer = transformers.AutoTokenizer.from_pretrained(
                self.model_name
            )
            model = transformers.AutoModelForSequenceClassification.from_pretrained(
                self.model_name
            )
            # stored as float16; float32 is the safe choice on a CPU
            self._model = model.float().eval()
        return self._tokenizer, self._model


class NLIBaseline:
    """Checks a claim with at most 3 tool calls (the fixed pipeline's searches) and
    no language model."""

    def __init__(
        self,
        scorer: NLIScorer,
        tools: ToolBox,
        k: int = 3,
        threshold: float = 0.5,
        local_tool: str = "retrieve_evidence",
        web_tool: str = "web_search",
        page_tool: str = "fetch_page",
    ):
        self.scorer = scorer
        self.tools = tools
        self.k = k
        self.threshold = threshold
        self.local_tool, self.web_tool, self.page_tool = local_tool, web_tool, page_tool
        self.last_joint: NLIScores | None = None  # the last claim's scores, for traces
        self.last_scores: list[tuple[NLIScores, Evidence]] = []

    async def check(self, claim: Claim) -> AgentRun:
        self.last_joint, self.last_scores = None, []
        if claim.kind is ClaimKind.PREDICTION:
            return AgentRun(
                _verdict(
                    claim,
                    VerdictLabel.UNVERIFIABLE,
                    "A prediction about the future can't be checked yet.",
                    1.0,
                )
            )
        budget = ToolBudget(max_calls=3)
        evidence = await fixed_evidence(
            self.tools,
            claim,
            self.k,
            budget,
            self.local_tool,
            self.web_tool,
            self.page_tool,
        )  # the fixed pipeline's searches
        if not evidence:
            return AgentRun(
                _verdict(
                    claim,
                    VerdictLabel.UNVERIFIABLE,
                    "No evidence was found for this claim.",
                    1.0,
                ),
                list(budget.calls),
            )

        # the model runs on the CPU and blocks, so it scores in a worker thread
        joint = await asyncio.to_thread(
            self.scorer.score, " ".join(e.quote for e in evidence), claim.text
        )
        self.last_joint = joint
        self.last_scores = [
            (await asyncio.to_thread(self.scorer.score, e.quote, claim.text), e)
            for e in evidence
        ]
        if (
            joint.contradiction >= self.threshold
            and joint.contradiction >= joint.entailment
        ):
            verdict = self._cited(
                claim,
                VerdictLabel.REFUTED_MAJOR,
                joint.contradiction,
                "contradiction",
                evidence,
            )
        elif joint.entailment >= self.threshold:
            verdict = self._cited(
                claim, VerdictLabel.SUPPORTED, joint.entailment, "entailment", evidence
            )
        else:
            verdict = _verdict(
                claim,
                VerdictLabel.UNVERIFIABLE,
                f"NLI: the evidence neither supports nor contradicts the claim "
                f"(neutral p = {joint.neutral:.2f}).",
                joint.neutral,
            )
        return AgentRun(verdict, list(budget.calls), evidence)

    def _cited(
        self,
        claim: Claim,
        label: VerdictLabel,
        p: float,
        direction: str,
        evidence: list[Evidence],
    ) -> Verdict:
        """A verdict quoting the passage that, alone, points most strongly in
        `direction`."""
        _, passage = max(self.last_scores, key=lambda se: getattr(se[0], direction))
        n = evidence.index(passage) + 1
        verb = "supports" if direction == "entailment" else "contradicts"
        return Verdict(
            claim_id=claim.claim_id,
            label=label,
            quotes=[passage.quote],
            urls=[passage.url],
            confidence=p,
            rationale=f"NLI: the evidence {verb} the claim (p = {p:.2f}); "
            f"the clearest passage is [{n}].",
        )


def _verdict(
    claim: Claim, label: VerdictLabel, rationale: str, confidence: float
) -> Verdict:
    return Verdict(
        claim_id=claim.claim_id, label=label, rationale=rationale, confidence=confidence
    )

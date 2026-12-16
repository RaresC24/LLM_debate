from __future__ import annotations

import logging
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from arena.verifier.agent import AgentRun
from arena.verifier.citations import cite
from arena.verifier.llm import ChatBackend, StructuredModel, StructuredOutputError
from arena.verifier.models import Claim, ClaimKind, Evidence, Verdict, VerdictLabel
from arena.verifier.tools import ToolBox, ToolBudget, render

log = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).parent / "prompts" / "fixed_verdict_v1.md"


class VerdictAnswer(BaseModel):
    """The model's one answer, as strict JSON."""

    model_config = ConfigDict(extra="forbid")
    label: VerdictLabel
    quotes: list[str] = Field(default_factory=list)
    urls: list[str] = Field(default_factory=list)
    rationale: str = Field(min_length=1)


async def fixed_evidence(
    tools: ToolBox,
    claim: Claim,
    k: int,
    budget: ToolBudget,
    local_tool: str = "retrieve_evidence",
    web_tool: str = "web_search",
    page_tool: str = "fetch_page",
) -> list[Evidence]:
    """The baselines' fixed searches: the local evidence with the claim's own words;
    only if that found nothing, the web the same way, and then the page of its
    first result."""
    evidence = (
        await tools.call(local_tool, {"query": claim.text, "k": k}, budget)
    ).evidence
    if evidence:
        return evidence
    leads = (
        await tools.call(web_tool, {"query": claim.text, "k": k}, budget)
    ).data or []
    if not leads:
        return []
    return (await tools.call(page_tool, {"url": leads[0].url}, budget)).evidence


class FixedPipeline:
    """Checks a claim with at most 3 tool calls (local search; or web search and its
    first page) and 1 model call."""

    def __init__(
        self,
        backend: ChatBackend,
        tools: ToolBox,
        k: int = 3,
        think: bool = False,
        max_retries: int = 2,
        prompt: str | None = None,
        local_tool: str = "retrieve_evidence",
        web_tool: str = "web_search",
        page_tool: str = "fetch_page",
    ):
        self.model = StructuredModel(backend, VerdictAnswer, max_retries=max_retries)
        self.tools = tools
        self.k = k
        self.think = think
        self.system_prompt = prompt or PROMPT_PATH.read_text(encoding="utf-8")
        self.local_tool, self.web_tool, self.page_tool = local_tool, web_tool, page_tool

    async def check(self, claim: Claim) -> AgentRun:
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
        )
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

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self._question(claim, evidence)},
        ]
        try:
            answer = await self.model.generate(messages, think=self.think)
        except StructuredOutputError as e:
            log.warning("no valid verdict for %s: %s", claim.claim_id, e)
            verdict = _verdict(
                claim,
                VerdictLabel.UNVERIFIABLE,
                "The model gave no valid answer, so the claim was not checked.",
                0.0,
            )
            return AgentRun(verdict, list(budget.calls), evidence, messages)
        messages.append({"role": "assistant", "content": answer.model_dump_json()})

        quotes, urls = cite(answer.quotes, evidence)
        if answer.label is not VerdictLabel.UNVERIFIABLE and not quotes:
            verdict = _verdict(
                claim,
                VerdictLabel.UNVERIFIABLE,
                "The model's verdict cited nothing the tools had returned.",
                0.0,
            )
        else:
            # one sample, so confidence is trivially 1.0 (as for the agent, until commit
            # 5)
            verdict = Verdict(
                claim_id=claim.claim_id,
                label=answer.label,
                quotes=quotes,
                urls=urls,
                rationale=answer.rationale,
                confidence=1.0,
            )
        return AgentRun(verdict, list(budget.calls), evidence, messages)

    def _question(self, claim: Claim, evidence: list[Evidence]) -> str:
        text = f'Claim: "{claim.text}"'
        if claim.named_source:
            text += f"\nThe speaker cites: {claim.named_source}"
        switch = "/think" if self.think else "/no_think"
        return f"{text}\n\nEvidence:\n{render(evidence).text}\n{switch}"


def _verdict(
    claim: Claim, label: VerdictLabel, rationale: str, confidence: float
) -> Verdict:
    return Verdict(
        claim_id=claim.claim_id, label=label, rationale=rationale, confidence=confidence
    )

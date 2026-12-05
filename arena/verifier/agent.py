

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from string import Template
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, model_validator

from arena.core.llm import ChatBackend, StructuredModel, StructuredOutputError
from arena.core.schemas import Claim, ClaimKind, Evidence, Verdict, VerdictLabel
from arena.verifier.tools import MAX_TOOL_CALLS, ToolBox, ToolBudget, ToolCall

log = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).parent / "prompts" / "agent_v1.md"
BUDGET_USED_UP = "The tool budget is used up. Give your verdict now, using only the results above."
MAX_REJECTIONS = 2  # verdicts sent back for citing nothing found, before the agent gives up


class AgentStep(BaseModel):
    """One decision, exactly as the model must write it: call a tool, or give the verdict."""

    model_config = ConfigDict(extra="forbid")
    action: Literal["tool", "verdict"]
    tool: str | None = None
    args: dict[str, Any] = Field(default_factory=dict)
    label: VerdictLabel | None = None
    quotes: list[str] = Field(default_factory=list)
    urls: list[str] = Field(default_factory=list)
    rationale: str | None = None

    @model_validator(mode="after")
    def _fields_match_the_action(self) -> AgentStep:
        if self.action == "tool" and not self.tool:
            raise ValueError('a "tool" step needs "tool"')
        if self.action == "verdict" and (self.label is None or not self.rationale):
            raise ValueError('a "verdict" step needs "label" and "rationale"')
        return self


class AgentState(TypedDict):
    """What the graph carries from node to node while one claim is checked."""

    claim: Claim
    messages: list[dict[str, str]]
    budget: ToolBudget
    evidence: list[Evidence]
    step: AgentStep | None
    failed: bool
    rejections: int
    rejected: bool
    verdict: Verdict | None


@dataclass
class AgentRun:
    """The result for one claim: the verdict, and the trace of how the agent got there."""

    verdict: Verdict
    calls: list[ToolCall] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    messages: list[dict[str, str]] = field(default_factory=list)


class ClaimAgent:
    """Checks one claim at a time with the tools in `tools`, at most `max_calls` calls each."""

    def __init__(self, backend: ChatBackend, tools: ToolBox, max_calls: int = MAX_TOOL_CALLS,
                 per_tool: dict[str, int] | None = None, think: bool = False,
                 max_retries: int = 2, prompt: str | None = None):
        self.model = StructuredModel(backend, AgentStep, max_retries=max_retries)
        self.tools = tools
        self.max_calls = max_calls
        self.per_tool = dict(per_tool or {})
        self.think = think
        template = prompt or PROMPT_PATH.read_text(encoding="utf-8")
        self.system_prompt = Template(template).safe_substitute(
            tools=tools.describe(), max_calls=max_calls)
        self.graph = self._build_graph()

    def check(self, claim: Claim) -> AgentRun:
        """Check one claim. Predictions are labelled Unverifiable without calling anything."""
        if claim.kind is ClaimKind.PREDICTION:
            return AgentRun(self._unverifiable(
                claim, "A prediction about the future can't be checked yet.", confidence=1.0))
        budget = ToolBudget(max_calls=self.max_calls, per_tool=dict(self.per_tool))
        state: AgentState = {
            "claim": claim, "messages": self._first_messages(claim), "budget": budget,
            "evidence": [], "step": None, "failed": False, "rejections": 0, "rejected": False,
            "verdict": None,
        }
        # each tool call is 2 graph steps (decide, act); each sent-back verdict is 1 more; the
        # last decide and finish are 2 more
        limit = 2 * self.max_calls + MAX_REJECTIONS + 6
        end = self.graph.invoke(state, config={"recursion_limit": limit})
        return AgentRun(end["verdict"], list(budget.calls), end["evidence"], end["messages"])


    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("decide", self._decide)
        graph.add_node("act", self._act)
        graph.add_node("finish", self._finish)
        graph.add_edge(START, "decide")
        graph.add_conditional_edges("decide", self._route,
                                    {"act": "act", "decide": "decide", "finish": "finish"})
        graph.add_edge("act", "decide")
        graph.add_edge("finish", END)
        return graph.compile()

    def _decide(self, state: AgentState) -> dict:
        """Ask the model for its next step. Once the budget is used up, it must give a verdict."""
        messages = state["messages"]
        if state["budget"].left == 0 and not any(
                m["content"].startswith(BUDGET_USED_UP) for m in messages):
            messages = messages + [self._user(BUDGET_USED_UP)]
        try:
            step = self.model.generate(messages, think=self.think)
        except StructuredOutputError as e:
            log.warning("no valid agent step for %s: %s", state["claim"].claim_id, e)
            return {"messages": messages, "step": None, "failed": True, "rejected": False}
        problem = self._verdict_problem(step, state) if step.action == "verdict" else None
        if problem and state["rejections"] < MAX_REJECTIONS:
            # the rejected verdict is left out of the conversation, so the model doesn't anchor
            # on a guess made without (or against) the evidence
            log.info("verdict sent back for %s: %s", state["claim"].claim_id, problem)
            return {"messages": messages + [self._user(f"Verdict rejected: {problem}")],
                    "step": step, "rejections": state["rejections"] + 1, "rejected": True}
        reply = {"role": "assistant", "content": step.model_dump_json(exclude_defaults=True)}
        return {"messages": messages + [reply], "step": step, "rejected": False}

    def _route(self, state: AgentState) -> str:
        step = state["step"]
        if state["rejected"]:
            return "decide"
        if step is None or step.action == "verdict" or state["budget"].left == 0:
            return "finish"
        return "act"

    def _act(self, state: AgentState) -> dict:
        """Run the tool the model asked for (ToolBox checks it first) and show it the result."""
        step, budget = state["step"], state["budget"]
        result = self.tools.call(step.tool, step.args, budget)
        note = self._user(f"Result of {step.tool}:\n{result.text}\n\n"
                          f"Tool calls left: {budget.left}.")
        return {"messages": state["messages"] + [note],
                "evidence": state["evidence"] + result.evidence}

    def _finish(self, state: AgentState) -> dict:
        claim, step = state["claim"], state["step"]
        if step is not None and step.action == "verdict":
            quotes, urls = self._found_citations(step, state["evidence"])
            if step.label is not VerdictLabel.UNVERIFIABLE and not quotes:
                return {"verdict": self._unverifiable(
                    claim, "The model's verdict cited nothing the tools had returned.", 0.0)}
            # confidence: the share of samples that agree. One sample for now; the 3-sample
            # vote (self-consistency, P4 commit 5) makes it meaningful.
            return {"verdict": Verdict(claim_id=claim.claim_id, label=step.label, quotes=quotes,
                                       urls=urls, rationale=step.rationale, confidence=1.0)}
        if state["failed"]:
            reason = "The model gave no valid answer, so the claim was not checked."
        else:
            reason = f"No verdict within the budget of {self.max_calls} tool calls."
        return {"verdict": self._unverifiable(claim, reason, confidence=0.0)}



    def _verdict_problem(self, step: AgentStep, state: AgentState) -> str | None:
        """Why a verdict can't be accepted yet, or None. Said to the model so it can fix it."""
        if not state["budget"].calls and state["budget"].left > 0:
            return "call a tool to search for evidence before giving a verdict."
        if step.label is VerdictLabel.UNVERIFIABLE:
            return None
        quotes, urls = self._found_citations(step, state["evidence"])
        missing = ([q for q in step.quotes if q not in quotes]
                   + [u for u in step.urls if u not in urls])
        if not quotes:
            return ("a verdict other than unverifiable must quote at least one sentence from the "
                    "tool results above, word for word, with its URL.")
        if missing:
            return "these were not in any tool result: " + "; ".join(missing)
        return None

    @staticmethod
    def _found_citations(step: AgentStep, evidence: list[Evidence]) -> tuple[list[str], list[str]]:
        """The quotes and URLs of `step` that really appear in the evidence the tools returned.
        A quote may be part of a passage; case, spacing and outer quote marks don't matter."""
        passages = [_squash(e.quote) for e in evidence]
        found_urls = {e.url.rstrip("/") for e in evidence}
        quotes = [q for q in step.quotes
                  if len(_squash(q)) >= 10 and any(_squash(q) in p for p in passages)]
        urls = [u for u in step.urls if u.rstrip("/") in found_urls]
        return quotes, urls



    def _user(self, text: str) -> dict[str, str]:
        """A user message, ending with Qwen3's thinking switch (the thinking toggle)."""
        return {"role": "user", "content": f"{text}\n{'/think' if self.think else '/no_think'}"}

    def _first_messages(self, claim: Claim) -> list[dict[str, str]]:
        text = f'Claim to check: "{claim.text}"'
        if claim.named_source:
            text += f"\nThe speaker cites: {claim.named_source}"
        text += "\nStart by searching for evidence with a tool."
        return [{"role": "system", "content": self.system_prompt}, self._user(text)]

    @staticmethod
    def _unverifiable(claim: Claim, rationale: str, confidence: float) -> Verdict:
        return Verdict(claim_id=claim.claim_id, label=VerdictLabel.UNVERIFIABLE,
                       rationale=rationale, confidence=confidence)


def _squash(text: str) -> str:
    """Lowercase, single spaces, no outer quote marks or final full stop: for matching quotes."""
    return re.sub(r"\s+", " ", text).strip().strip("\"'“”‘’").rstrip(".").strip().lower()

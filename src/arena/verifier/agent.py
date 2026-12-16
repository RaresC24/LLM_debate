from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from string import Template
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, model_validator

from arena.verifier.citations import cite, squash
from arena.verifier.decompose import Decomposer, combine
from arena.verifier.llm import ChatBackend, StructuredModel, StructuredOutputError
from arena.verifier.models import (
    Claim,
    ClaimKind,
    Evidence,
    Page,
    SearchResult,
    Verdict,
    VerdictLabel,
)
from arena.verifier.recheck import urls_in
from arena.verifier.sources import mentions, source_names
from arena.verifier.tools import MAX_TOOL_CALLS, ToolBox, ToolBudget, ToolCall
from arena.verifier.voting import SAMPLES, SelfConsistency

log = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).parent / "prompts" / "agent_v2.md"
# the prompt's last search steps, by whether the tools reach the web (P3's tools, or
# the fakes); with web tools the prompt reads as it always has
WEB_STEPS = (
    "3. If the local collection still has nothing that settles the claim, use "
    "web_search. Its\n   results are leads, not evidence.\n"
    "4. fetch_page the most promising result and read it."
)
NO_WEB_STEPS = (
    "3. If the local collection still has nothing that settles the claim, give your "
    "verdict:\n   there is no web search here."
)
BUDGET_USED_UP = (
    "The tool budget is used up. Give your verdict now, using only the results above."
)
MAX_REJECTIONS = (
    2  # verdicts sent back for citing nothing found, before the agent gives up
)
REUSE_AT = (
    0.8  # how closely a ledger entry or a fact-check must match the claim to be reused
)
LOOKUP_TOOLS = ("ledger_lookup", "factcheck_lookup")
WRITE_TOOLS = ("ingest",)  # run by the code after a verdict, never offered to the model
MAX_TOOL_FAILURES = 2  # a tool that errors twice for one claim is probably down
DEFAULT_PER_TOOL = {"web_search": 3}  # web searches are the slow, rate-limited calls
SEARCH_TOOLS = ("retrieve_evidence", "web_search")
RATINGS = {  # a fact-checker's rating -> our label; any other rating is not reused
    "true": VerdictLabel.SUPPORTED,
    "mostly true": VerdictLabel.SUPPORTED,
    "correct": VerdictLabel.SUPPORTED,
    "accurate": VerdictLabel.SUPPORTED,
    "half true": VerdictLabel.REFUTED_MINOR,
    "mixture": VerdictLabel.REFUTED_MINOR,
    "misleading": VerdictLabel.REFUTED_MINOR,
    "partly false": VerdictLabel.REFUTED_MINOR,
    "exaggerated": VerdictLabel.REFUTED_MINOR,
    "mostly false": VerdictLabel.REFUTED_MAJOR,
    "false": VerdictLabel.REFUTED_MAJOR,
    "incorrect": VerdictLabel.REFUTED_MAJOR,
    "pants on fire": VerdictLabel.REFUTED_MAJOR,
}


class AgentStep(BaseModel):
    """One decision, exactly as the model must write it: call a tool, or give the
    verdict."""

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
    leads: list[str]  # URLs from web_search: the only pages fetch_page may read
    fetched: list[str]  # pages read: a verdict citing one gets it ingested
    step: AgentStep | None
    failed: bool
    rejections: int
    rejected: bool
    verdict: Verdict | None


@dataclass
class AgentRun:
    """The result for one claim: the verdict, and the trace of how the checker got
    there. `route` is where the verdict came from: "prediction", "ledger",
    "factcheck", "search", or "split" (checked in parts, kept in `parts`). `votes`
    are the self-consistency samples."""

    verdict: Verdict
    calls: list[ToolCall] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    messages: list[dict[str, str]] = field(default_factory=list)
    route: str = "search"
    votes: list[VerdictLabel] = field(default_factory=list)
    parts: list[AgentRun] = field(default_factory=list)


class ClaimAgent:
    """The agentic verifier (R5): reuses a verdict from the ledger or a fact-check
    when one matches; otherwise searches the local evidence, rewrites its queries,
    falls back to the web, and gives a verdict that cites only what it read. A web
    page the verdict cites is then ingested, so later claims find it locally.

    Commit 5 adds: a compound claim is split into parts checked one by one (R4); the
    verdict is voted on by several samples, and their agreement is the confidence
    (self-consistency); and a claim citing a source with no trace even on the web is
    refuted (fabricated-source rule)."""

    def __init__(
        self,
        backend: ChatBackend,
        tools: ToolBox,
        max_calls: int = MAX_TOOL_CALLS,
        per_tool: dict[str, int] | None = None,
        think: bool = False,
        max_retries: int = 2,
        prompt: str | None = None,
        use_ledger: bool = True,
        use_factchecks: bool = True,
        reuse_at: float = REUSE_AT,
        samples: int = SAMPLES,
        decompose: bool = True,
        check_sources: bool = True,
    ):
        self.model = StructuredModel(backend, AgentStep, max_retries=max_retries)
        self.voter = (
            SelfConsistency(
                backend, samples=samples, think=think, max_retries=max_retries
            )
            if samples > 1
            else None
        )
        self.splitter = (
            Decomposer(backend, think=think, max_retries=max_retries)
            if decompose
            else None
        )
        self.check_sources = check_sources
        self.tools = tools
        self.max_calls = max_calls
        self.per_tool = {**DEFAULT_PER_TOOL, **(per_tool or {})}
        self.ingested: set[str] = set()  # pages this agent has added, across claims
        self.think = think
        self.use_ledger, self.use_factchecks, self.reuse_at = (
            use_ledger,
            use_factchecks,
            reuse_at,
        )
        template = prompt or PROMPT_PATH.read_text(encoding="utf-8")
        self.system_prompt = Template(template).safe_substitute(
            tools=tools.describe(exclude=LOOKUP_TOOLS + WRITE_TOOLS),
            max_calls=max_calls,
            web_steps=WEB_STEPS if "web_search" in tools.tools else NO_WEB_STEPS,
        )
        self.graph = self._build_graph()

    async def check(self, claim: Claim, defence: str | None = None) -> AgentRun:
        """Check one claim, cheapest source first: a prediction needs nothing; then
        the ledger and the fact-checks; then, split into parts if it is compound,
        the search loop and the vote; last, the fabricated-source rule.

        With a `defence` (the debater's answer to a refutation), it is a recheck: the
        ledger is skipped (it holds the refutation itself), the claim isn't split,
        the model sees the defence, and it may fetch any URL the defence gives. The
        defence is not evidence: a verdict can still only quote what the tools
        return."""
        if claim.kind is ClaimKind.PREDICTION:
            return AgentRun(
                self._unverifiable(
                    claim,
                    "A prediction about the future can't be checked yet.",
                    confidence=1.0,
                ),
                route="prediction",
            )
        if defence is not None:
            return await self._check_source(
                claim, await self._search(claim, self.max_calls, defence)
            )
        lookups = ToolBudget(
            max_calls=len(LOOKUP_TOOLS)
        )  # cheap reads, outside the 8 calls
        reused = await self._reuse(claim, lookups)
        if reused is not None:
            return reused
        parts = await self.splitter.split(claim) if self.splitter else [claim.text]
        if len(parts) > 1:
            run = await self._check_parts(claim, parts)
        else:
            run = await self._search(claim, self.max_calls)
        run.calls = lookups.calls + run.calls
        return await self._check_source(claim, run)

    async def _check_parts(self, claim: Claim, parts: list[str]) -> AgentRun:
        """R4: each part is checked like a claim of its own (ledger, fact-checks,
        search, vote), sharing the claim's tool budget, and the verdicts are
        combined."""
        per_part = max(2, self.max_calls // len(parts))
        runs = []
        for n, text in enumerate(parts, start=1):
            part = claim.model_copy(
                update={
                    "claim_id": f"{claim.claim_id}.{n}",
                    "text": text,
                    "named_source": None,
                }
            )
            lookups = ToolBudget(max_calls=len(LOOKUP_TOOLS))
            run = await self._reuse(part, lookups)
            if run is None:
                run = await self._search(part, per_part)
                run.calls = lookups.calls + run.calls
            runs.append(run)
        return AgentRun(
            combine(claim, parts, runs),
            [c for r in runs for c in r.calls],
            [e for r in runs for e in r.evidence],
            route="split",
            parts=runs,
        )

    async def _search(
        self, claim: Claim, max_calls: int, defence: str | None = None
    ) -> AgentRun:
        """The search loop (the LangGraph graph), then the vote, then ingest."""
        budget = ToolBudget(max_calls=max_calls, per_tool=dict(self.per_tool))
        state: AgentState = {
            "claim": claim,
            "messages": self._first_messages(claim, defence),
            "budget": budget,
            "evidence": [],
            "leads": urls_in(defence or ""),
            "fetched": [],
            "step": None,
            "failed": False,
            "rejections": 0,
            "rejected": False,
            "verdict": None,
        }
        # each tool call is 2 graph steps (decide, act); each sent-back verdict is 1
        # more; the last decide and finish are 2 more
        limit = 2 * max_calls + MAX_REJECTIONS + 6
        end = await self.graph.ainvoke(state, config={"recursion_limit": limit})
        verdict, votes = end["verdict"], []
        if self.voter is not None and end["evidence"]:
            # the agent's own verdict is the first sample, unless it was forced
            # (confidence 0)
            first = verdict if verdict.confidence > 0 else None
            voted = await self.voter.vote(claim, end["evidence"], first)
            if voted is not None:
                verdict, votes = voted
        writes = await self._ingest_cited(verdict, end["fetched"])
        return AgentRun(
            verdict,
            budget.calls + writes,
            end["evidence"],
            end["messages"],
            votes=votes,
        )

    async def _check_source(self, claim: Claim, run: AgentRun) -> AgentRun:
        """The fabricated-source rule (team plan): a claim that names a specific
        source, and ends unverifiable with no trace of that source even on the
        web, is refuted_major. An invented study would otherwise cost nothing. The
        debater can overturn it by giving the source."""
        names = source_names(claim.named_source or "")
        if not (
            self.check_sources
            and names
            and run.verdict.label is VerdictLabel.UNVERIFIABLE
            and "web_search" in self.tools.tools
        ):
            return run
        if any(mentions(f"{e.title or ''} {e.quote}", names) for e in run.evidence):
            return run  # the source turned up in what was found
        search = ToolBudget(max_calls=1)
        result = await self.tools.call(
            "web_search",
            {"query": f"{claim.named_source} {claim.text}", "k": 5},
            search,
        )
        run.calls = run.calls + search.calls
        if not result.ok or any(
            mentions(f"{r.title} {r.snippet}", names) for r in result.data or []
        ):
            return (
                run  # the source exists (or the search failed): no ground for the rule
            )
        run.verdict = Verdict(
            claim_id=claim.claim_id,
            label=VerdictLabel.REFUTED_MAJOR,
            confidence=1.0,
            rationale=f'The claim cites "{claim.named_source}", but no trace of that '
            f"source was "
            f"found, even on the web (fabricated-source rule). The debater can "
            f"overturn this by providing the source.",
        )
        return run

    async def _ingest_cited(
        self, verdict: Verdict, fetched: list[str]
    ) -> list[ToolCall]:
        """The ingest decision, as a rule: a web page the verdict cites was useful,
        and its quotes were checked, so it goes into the local collection (only
        with a write token, which the fake toolbox simulates). Pages read but not
        cited are left out."""
        if "ingest" not in self.tools.tools:
            return []
        pages = [u for u in verdict.urls if u in fetched and u not in self.ingested]
        writes = ToolBudget(max_calls=len(pages))
        for url in pages:
            if (await self.tools.call("ingest", {"url": url}, writes)).ok:
                self.ingested.add(url)
        return writes.calls

    async def _reuse(self, claim: Claim, lookups: ToolBudget) -> AgentRun | None:
        """The plan's step [2]: a close enough match in the ledger or a professional
        fact-check gives the verdict, with no model call and no search."""
        if self.use_ledger and "ledger_lookup" in self.tools.tools:
            for entry in await self._lookup("ledger_lookup", claim, lookups):
                if (entry.score or 0) >= self.reuse_at:
                    old = entry.verdict
                    verdict = Verdict(
                        claim_id=claim.claim_id,
                        label=old.label,
                        quotes=old.quotes,
                        urls=old.urls,
                        confidence=old.confidence,
                        rationale=f"Reused from the ledger ({entry.claim_id}, match "
                        f"{entry.score:.2f}): {old.rationale}",
                    )
                    return AgentRun(verdict, list(lookups.calls), route="ledger")
        if self.use_factchecks and "factcheck_lookup" in self.tools.tools:
            for check in await self._lookup("factcheck_lookup", claim, lookups):
                label = RATINGS.get(check.rating.strip().lower())
                if label is not None and (check.score or 0) >= self.reuse_at:
                    verdict = Verdict(
                        claim_id=claim.claim_id,
                        label=label,
                        quotes=[check.claim],
                        urls=[check.url],
                        confidence=1.0,
                        rationale=f"{check.publisher} rated the matching claim "
                        f'"{check.claim}" '
                        f"as {check.rating} (match {check.score:.2f}).",
                    )
                    return AgentRun(verdict, list(lookups.calls), route="factcheck")
        return None

    async def _lookup(self, tool: str, claim: Claim, lookups: ToolBudget) -> list:
        return (await self.tools.call(tool, {"claim": claim.text}, lookups)).data or []

    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("decide", self._decide)
        graph.add_node("act", self._act)
        graph.add_node("finish", self._finish)
        graph.add_edge(START, "decide")
        graph.add_conditional_edges(
            "decide",
            self._route,
            {"act": "act", "decide": "decide", "finish": "finish"},
        )
        graph.add_edge("act", "decide")
        graph.add_edge("finish", END)
        return graph.compile()

    async def _decide(self, state: AgentState) -> dict:
        """Ask the model for its next step. Once the budget is used up, it must give
        a verdict."""
        messages = state["messages"]
        if state["budget"].left == 0 and not any(
            m["content"].startswith(BUDGET_USED_UP) for m in messages
        ):
            messages = [*messages, self._user(BUDGET_USED_UP)]
        try:
            step = await self.model.generate(messages, think=self.think)
        except StructuredOutputError as e:
            log.warning("no valid agent step for %s: %s", state["claim"].claim_id, e)
            return {
                "messages": messages,
                "step": None,
                "failed": True,
                "rejected": False,
            }
        problem = (
            self._verdict_problem(step, state) if step.action == "verdict" else None
        )
        if problem and state["rejections"] < MAX_REJECTIONS:
            # the rejected verdict is left out of the conversation, so the model doesn't
            # anchor on a guess made without (or against) the evidence
            log.info("verdict sent back for %s: %s", state["claim"].claim_id, problem)
            return {
                "messages": [*messages, self._user(f"Verdict rejected: {problem}")],
                "step": step,
                "rejections": state["rejections"] + 1,
                "rejected": True,
            }
        reply = {
            "role": "assistant",
            "content": step.model_dump_json(exclude_defaults=True),
        }
        return {"messages": [*messages, reply], "step": step, "rejected": False}

    def _route(self, state: AgentState) -> str:
        step = state["step"]
        if state["rejected"]:
            return "decide"
        if step is None or step.action == "verdict" or state["budget"].left == 0:
            return "finish"
        return "act"

    async def _act(self, state: AgentState) -> dict:
        """Run the tool the model asked for, if the routing rules allow it (ToolBox
        checks the rest), and show the model the result."""
        step, budget = state["step"], state["budget"]
        if step is None or step.tool is None:  # _route sends only a tool step here
            raise RuntimeError("the act step needs a tool call")
        problem = self._call_problem(step, state)
        if problem:
            budget.calls.append(
                ToolCall(step.tool, dict(step.args), ok=False, error=problem)
            )
            note = self._user(f"Refused: {problem}\n\nTool calls left: {budget.left}.")
            return {"messages": state["messages"] + [note]}
        result = await self.tools.call(step.tool, step.args, budget)
        note = self._user(
            f"Result of {step.tool}:\n{result.text}\n\nTool calls left: {budget.left}."
        )
        update: dict = {
            "messages": state["messages"] + [note],
            "evidence": state["evidence"] + result.evidence,
        }
        if (
            isinstance(result.data, list)
            and result.data
            and all(isinstance(r, SearchResult) for r in result.data)
        ):
            update["leads"] = state["leads"] + [r.url for r in result.data]
        elif isinstance(result.data, Page):
            update["fetched"] = state["fetched"] + [result.data.url]
        return update

    def _call_problem(self, step: AgentStep, state: AgentState) -> str | None:
        """Branched routing, enforced in code: why this call isn't allowed yet, or
        None."""
        tool, args, calls = step.tool, step.args, state["budget"].calls
        done = {c.tool for c in calls if c.ok}
        # errors from the tool itself (its server is down, say), not refusals
        failed = Counter(
            c.tool
            for c in calls
            if not c.ok and (c.error or "").startswith(f"{c.tool} failed")
        )
        if tool is not None and failed[tool] >= MAX_TOOL_FAILURES:
            return (
                f"{tool} has failed {failed[tool]} times for this claim, so it is "
                "probably down: give your verdict with the evidence you have."
            )
        if tool in LOOKUP_TOOLS:
            return (
                "the ledger and the fact-checks were already looked up before you "
                "started."
            )
        if tool in WRITE_TOOLS:
            return (
                "a page you fetched and cite is ingested automatically after your "
                "verdict."
            )
        if (
            tool == "web_search"
            and "retrieve_evidence" in self.tools.tools
            and "retrieve_evidence" not in done
            and not failed["retrieve_evidence"]  # tried, but the collection is down
        ):
            return "search the local evidence (retrieve_evidence) before the web."
        if tool == "fetch_page" and args.get("url") not in state["leads"]:
            return "fetch only a URL from your web_search results."
        if tool in SEARCH_TOOLS:
            query = squash(str(args.get("query", "")))
            if any(
                c.ok
                and c.tool == tool
                and squash(str(c.args.get("query", ""))) == query
                for c in calls
            ):  # only searches that ran: a refused one may be tried later
                return (
                    "you already ran that search; rewrite the query (other words, "
                    "names or numbers)."
                )
        return None

    def _finish(self, state: AgentState) -> dict:
        claim, step = state["claim"], state["step"]
        # AgentStep's validator makes a verdict carry its label and rationale
        if (
            step is not None
            and step.action == "verdict"
            and step.label is not None
            and step.rationale is not None
        ):
            quotes, urls = cite(step.quotes, state["evidence"])
            if step.label is not VerdictLabel.UNVERIFIABLE and not quotes:
                return {
                    "verdict": self._unverifiable(
                        claim,
                        "The model's verdict cited nothing the tools had returned.",
                        0.0,
                    )
                }
            # confidence: the share of samples that agree. The self-consistency vote
            # sets it when there are several samples.
            return {
                "verdict": Verdict(
                    claim_id=claim.claim_id,
                    label=step.label,
                    quotes=quotes,
                    urls=urls,
                    rationale=step.rationale,
                    confidence=1.0,
                )
            }
        if state["failed"]:
            reason = "The model gave no valid answer, so the claim was not checked."
        else:
            reason = f"No verdict within the budget of {self.max_calls} tool calls."
        return {"verdict": self._unverifiable(claim, reason, confidence=0.0)}

    def _verdict_problem(self, step: AgentStep, state: AgentState) -> str | None:
        """Why a verdict can't be accepted yet, or None. Said to the model so it can
        fix it."""
        if not state["budget"].calls and state["budget"].left > 0:
            return "call a tool to search for evidence before giving a verdict."
        if step.label is VerdictLabel.UNVERIFIABLE:
            return None
        quotes, _ = cite(step.quotes, state["evidence"])
        if not quotes:
            return (
                "a verdict other than unverifiable must quote at least one sentence, "
                "word for "
                "word, from the local passages or the pages you fetched (search "
                "snippets can't be quoted)."
            )
        invented = [q for q in step.quotes if q not in quotes]
        if invented:
            return "these quotes are not in any passage or fetched page: " + "; ".join(
                invented
            )
        return None

    def _user(self, text: str) -> dict[str, str]:
        """A user message, ending with Qwen3's thinking switch (the thinking toggle)."""
        return {
            "role": "user",
            "content": f"{text}\n{'/think' if self.think else '/no_think'}",
        }

    def _first_messages(
        self, claim: Claim, defence: str | None = None
    ) -> list[dict[str, str]]:
        text = f'Claim to check: "{claim.text}"'
        if claim.named_source:
            text += f"\nThe speaker cites: {claim.named_source}"
        if defence is not None:
            text += (
                f'\nThis claim was refuted, and the speaker defends it: "{defence}"\n'
                "Check whether the defence holds: search for what it points to, and "
                "fetch "
                "any URL it gives. The defence itself is not evidence: quote only what "
                "the tools return."
            )
        text += "\nStart by searching for evidence with a tool."
        return [{"role": "system", "content": self.system_prompt}, self._user(text)]

    @staticmethod
    def _unverifiable(claim: Claim, rationale: str, confidence: float) -> Verdict:
        return Verdict(
            claim_id=claim.claim_id,
            label=VerdictLabel.UNVERIFIABLE,
            rationale=rationale,
            confidence=confidence,
        )

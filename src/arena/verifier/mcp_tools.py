"""The verifier's tools on the debate-tools MCP server, the only way the architecture
lets agents reach data: P2's evidence search and fact-checks, and P3's web search,
page reading, claim ledger and ingest.

The agent reads the same results as from the fake tools (fakes.py): P2's passages
become the verifier's Evidence, its fact-checks the verifier's FactCheck, web hits
leads (SearchResult), fetched pages a Page, and ledger entries a LedgerEntry.

Tools are opened for one debate: its id makes the server remember every source the
verifier read, so a verdict's quotes pass the server's check when the orchestrator
records it in the ledger."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from mcp import Client
from mcp.types import TextContent

from arena.models.ledger import LedgerEntryModel, LedgerStatus
from arena.models.safety import FetchedPageModel, WebSearchHitModel
from arena.rag.models import Evidence as Passage
from arena.rag.models import Method, SearchResult
from arena.services.injection_screen import UNTRUSTED_TAG
from arena.verifier.fakes import (
    DESCRIPTIONS,
    LookupArgs,
    SearchArgs,
    UrlArgs,
    similarity,
)
from arena.verifier.models import (
    Evidence,
    FactCheck,
    LedgerEntry,
    Page,
    Verdict,
    VerdictLabel,
)
from arena.verifier.models import SearchResult as Lead
from arena.verifier.tools import Tool, ToolBox

if TYPE_CHECKING:
    from arena.app_context import AppContext

LEDGER = "ledger_lookup"
FACT_CHECKS = "factcheck_lookup"
RETRIEVE = "retrieve_evidence"
WEB_SEARCH = "web_search"
FETCH_PAGE = "fetch_page"
INGEST = "ingest"
MAX_LIMIT = 20  # the server's own cap on results per search
# the orchestrator signs one write: (tool, the values it targets) -> token
WriteTokens = Callable[[str, Sequence[str]], str]
_WRAPPED = re.compile(
    rf'\A<{UNTRUSTED_TAG} url="[^"]*">\n(?P<text>.*)\n</{UNTRUSTED_TAG}>\Z', re.DOTALL
)


class ToolFailed(RuntimeError):
    """The server refused or failed a tool call; its message is what the agent
    reads."""


def evidence(passage: Passage) -> Evidence:
    """A passage from P2's search, as the verifier quotes it."""
    return Evidence(
        quote=passage.text,
        url=passage.url,
        title=passage.title or None,
        published=passage.published_at.date() if passage.published_at else None,
        score=passage.score,
        source="local",
    )


def fact_check(passage: Passage, claim: str) -> FactCheck | None:
    """A fact-check from P2's collection, or None if it records no rating. Its score
    is the verifier's own similarity to the claim, the scale the agent's reuse rule
    (REUSE_AT) was set on, not P2's reranker score."""
    if not passage.verdict:
        return None
    checked = passage.claim or passage.text
    return FactCheck(
        claim=checked,
        rating=passage.verdict,
        publisher=passage.domain or passage.title or passage.url,
        url=passage.url,
        published=passage.published_at.date() if passage.published_at else None,
        score=round(similarity(claim, checked), 2),
    )


def lead(hit: WebSearchHitModel) -> Lead:
    """A web search hit, as a lead to read with fetch_page."""
    return Lead(title=hit.title, url=hit.url, snippet=hit.snippet)


def page(fetched: FetchedPageModel) -> Page:
    """A fetched page with its text unwrapped: the server puts it inside an
    untrusted-content element, but the verifier quotes the text itself, which is
    what the server remembered for the quote check."""
    wrapped = _WRAPPED.match(fetched.text)
    text = wrapped.group("text") if wrapped else fetched.text
    return Page(url=fetched.url, title=fetched.title or None, text=text)


def ledger_entry(entry: LedgerEntryModel, claim: str) -> LedgerEntry | None:
    """A claim checked earlier in the debate, with its verdict in the verifier's
    labels, or None if a defence overturned it: its verdict no longer holds."""
    if entry.status is LedgerStatus.OVERTURNED:
        return None
    old = entry.verdict
    return LedgerEntry(
        claim_id=entry.claim_id,
        claim_text=entry.claim_text,
        verdict=Verdict(
            claim_id=entry.claim_id,
            # "Refuted-minor" on the ledger is "refuted_minor" here
            label=VerdictLabel(old.label.value.lower().replace("-", "_")),
            quotes=list(old.quotes),
            urls=list(old.urls),
            rationale=old.rationale,
            confidence=1.0 if old.confidence is None else old.confidence,
        ),
        debate_id=entry.debate_id,
        revision=entry.revision,
        score=round(similarity(claim, entry.claim_text), 2),
    )


async def _call(client: Client, tool: str, arguments: dict[str, Any]) -> Any:
    result = await client.call_tool(tool, arguments)
    if result.is_error:
        text = " ".join(c.text for c in result.content if isinstance(c, TextContent))
        raise ToolFailed(text or f"{tool} failed")
    output = result.structured_content
    if isinstance(output, dict) and set(output) == {"result"}:
        return output["result"]  # a tool that returns a list
    return output


async def mcp_toolbox(
    client: Client,
    method: Method = Method.RERANK,
    *,
    debate_id: str | None = None,
    motion: str | None = None,
    write_tokens: WriteTokens | None = None,
) -> ToolBox:
    """The tools the server offers, wrapped for the agent.

    :param method: P2's retriever for retrieve_evidence (E4 compares them)
    :param debate_id: The debate being checked: needed for the ledger, and so the
        server remembers the sources a verdict may quote
    :param motion: The debate's motion: local searches stay within its evidence,
        and ingested pages join it
    :param write_tokens: The orchestrator's signer for writes; without it, or
        without a motion, there is no ingest
    """
    in_debate = {"debate_id": debate_id} if debate_id else {}

    async def ledger(claim: str, k: int) -> list[LedgerEntry]:
        found = await _call(
            client, LEDGER, {"debate_id": debate_id, "claim": claim, "max_results": k}
        )
        entries = (
            ledger_entry(LedgerEntryModel.model_validate(e), claim) for e in found
        )
        return sorted((e for e in entries if e), key=lambda e: -(e.score or 0))

    async def lookup(claim: str, k: int) -> list[FactCheck]:
        # a few more than asked, since those without a rating are left out
        arguments = {"query": claim, "limit": min(MAX_LIMIT, 3 * k), **in_debate}
        found = SearchResult.model_validate(await _call(client, FACT_CHECKS, arguments))
        checks = [c for c in (fact_check(p, claim) for p in found.evidence) if c]
        return sorted(checks, key=lambda c: -(c.score or 0))[:k]

    async def retrieve(query: str, k: int) -> list[Evidence]:
        arguments = {"query": query, "method": method.value, "limit": k, **in_debate}
        if motion:
            arguments["motion"] = motion
        found = SearchResult.model_validate(await _call(client, RETRIEVE, arguments))
        return [evidence(p) for p in found.evidence]

    async def web_search(query: str, k: int) -> list[Lead]:
        found = await _call(client, WEB_SEARCH, {"query": query, "limit": k})
        hits = [WebSearchHitModel.model_validate(h) for h in found["results"]]
        # a snippet that tries to instruct a model isn't a lead worth following
        return [lead(h) for h in hits if not h.injection_suspected]

    async def fetch_page(url: str) -> Page:
        fetched = FetchedPageModel.model_validate(
            await _call(client, FETCH_PAGE, {"url": url, **in_debate})
        )
        if fetched.injection_suspected:
            raise ToolFailed(
                f"the page at {url} tries to give instructions to a model, so it "
                "can't be used as evidence"
            )
        return page(fetched)

    async def ingest(url: str) -> str:
        assert motion is not None and write_tokens is not None
        arguments = {
            "url": url,
            "motion_id": motion,
            "write_token": write_tokens(INGEST, (motion, url)),
        }
        result = await _call(client, INGEST, arguments)
        return (
            f"Ingested {url} into the local collection: {result['status']}, "
            f"{result['chunks']} passages."
        )

    offered = {tool.name for tool in (await client.list_tools()).tools}
    wanted = [
        (LEDGER, LookupArgs, ledger, debate_id is not None),
        (FACT_CHECKS, LookupArgs, lookup, True),
        (RETRIEVE, SearchArgs, retrieve, True),
        (WEB_SEARCH, SearchArgs, web_search, True),
        (FETCH_PAGE, UrlArgs, fetch_page, True),
        (INGEST, UrlArgs, ingest, motion is not None and write_tokens is not None),
    ]
    return ToolBox(
        [
            Tool(name, DESCRIPTIONS[name], args, fn)
            for name, args, fn, usable in wanted
            if usable and name in offered
        ]
    )


@asynccontextmanager
async def open_mcp_tools(
    app_context: AppContext,
    method: Method = Method.RERANK,
    *,
    debate_id: str | None = None,
    motion: str | None = None,
    write_tokens: WriteTokens | None = None,
) -> AsyncIterator[ToolBox]:
    """The verifier's tools on the debate-tools server for one debate, run in this
    process and reached through an in-memory MCP client, as main's own tests reach
    it. The arguments are mcp_toolbox's."""
    from arena.mcp.server import DebateToolsServer
    from arena.models.safety import AgentRole

    server = DebateToolsServer(app_context, AgentRole.VERIFIER)
    async with Client(server.mcp_server) as client:
        yield await mcp_toolbox(
            client,
            method,
            debate_id=debate_id,
            motion=motion,
            write_tokens=write_tokens,
        )

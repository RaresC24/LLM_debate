"""The verifier's tools on the debate-tools MCP server, the only way the architecture
lets agents reach data: P2's evidence search and fact-checks today, and the web and
the ledger once P3's tools are on the server.

The agent reads the same results as from the fake tools (fakes.py): P2's passages
become the verifier's Evidence, its fact-checks the verifier's FactCheck."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from mcp import Client
from mcp.types import TextContent

from arena.rag.models import Evidence as Passage
from arena.rag.models import Method, SearchResult
from arena.verifier.fakes import LookupArgs, SearchArgs, similarity
from arena.verifier.models import Evidence, FactCheck
from arena.verifier.tools import Tool, ToolBox

if TYPE_CHECKING:
    from arena.app_context import AppContext

RETRIEVE = "retrieve_evidence"
FACT_CHECKS = "factcheck_lookup"
MAX_LIMIT = 20  # the server's own cap on results per search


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


async def _search(client: Client, tool: str, arguments: dict[str, Any]) -> SearchResult:
    result = await client.call_tool(tool, arguments)
    if result.is_error:
        text = " ".join(c.text for c in result.content if isinstance(c, TextContent))
        raise ToolFailed(text or f"{tool} failed")
    return SearchResult.model_validate(result.structured_content)


async def mcp_toolbox(client: Client, method: Method = Method.RERANK) -> ToolBox:
    """The tools the server offers, wrapped for the agent. `method` is P2's
    retriever for retrieve_evidence (E4 compares them)."""

    async def retrieve(query: str, k: int) -> list[Evidence]:
        found = await _search(
            client, RETRIEVE, {"query": query, "method": method.value, "limit": k}
        )
        return [evidence(p) for p in found.evidence]

    async def lookup(claim: str, k: int) -> list[FactCheck]:
        # a few more than asked, since those without a rating are left out
        found = await _search(
            client, FACT_CHECKS, {"query": claim, "limit": min(MAX_LIMIT, 3 * k)}
        )
        checks = [c for c in (fact_check(p, claim) for p in found.evidence) if c]
        return sorted(checks, key=lambda c: -(c.score or 0))[:k]

    offered = {tool.name for tool in (await client.list_tools()).tools}
    tools = []
    if FACT_CHECKS in offered:
        tools.append(
            Tool(
                FACT_CHECKS,
                "Find a professional fact-check of a matching claim.",
                LookupArgs,
                lookup,
            )
        )
    if RETRIEVE in offered:
        tools.append(
            Tool(
                RETRIEVE,
                "Search the local evidence collection. Cheap: try it first.",
                SearchArgs,
                retrieve,
            )
        )
    return ToolBox(tools)


@asynccontextmanager
async def open_mcp_tools(
    app_context: AppContext, method: Method = Method.RERANK
) -> AsyncIterator[ToolBox]:
    """The verifier's tools on the debate-tools server, run in this process and
    reached through an in-memory MCP client, as main's own tests reach it."""
    from arena.mcp.server import DebateToolsServer
    from arena.models.safety import AgentRole

    server = DebateToolsServer(app_context, AgentRole.VERIFIER)
    async with Client(server.mcp_server) as client:
        yield await mcp_toolbox(client, method)

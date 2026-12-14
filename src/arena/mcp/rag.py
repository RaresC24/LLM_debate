from typing import Annotated

from mcp.server.mcpserver import Context
from pydantic import Field

from arena.app_context import AppContext
from arena.rag.constants import DEFAULT_RESULTS
from arena.rag.models import (
    Corpus,
    Method,
    QueryText,
    SearchFilters,
    SearchRequest,
    SearchResult,
)
from arena.services.injection_screen import find_injection_attempts

Limit = Annotated[int, Field(ge=1, le=20)]
DebateIdForQuotes = Annotated[
    str | None,
    Field(
        description="Id of the debate you check claims for; without it, a verdict "
        "can't quote what this returns"
    ),
]


async def retrieve_evidence(
    context: Context[AppContext],
    query: QueryText,
    motion: str | None = None,
    domain: str | None = None,
    method: Method = Method.RERANK,
    limit: Limit = DEFAULT_RESULTS,
    debate_id: DebateIdForQuotes = None,
) -> SearchResult:
    """Retrieve cited passages from the evidence corpus for a claim or question."""
    request = SearchRequest(
        query=query,
        method=method,
        limit=limit,
        filters=SearchFilters(motion=motion, domain=domain),
    )
    return await _search_and_remember(context, request, debate_id)


async def factcheck_lookup(
    context: Context[AppContext],
    query: QueryText,
    domain: str | None = None,
    limit: Limit = DEFAULT_RESULTS,
    debate_id: DebateIdForQuotes = None,
) -> SearchResult:
    """Find relevant professional fact-checks with their quotes and recorded rating."""
    request = SearchRequest(
        query=query,
        corpus=Corpus.FACTCHECKS,
        limit=limit,
        filters=SearchFilters(domain=domain),
    )
    return await _search_and_remember(context, request, debate_id)


async def _search_and_remember(
    context: Context[AppContext], request: SearchRequest, debate_id: str | None
) -> SearchResult:
    """Search, and remember the passages for the debate so verdicts can quote them."""
    app_context = context.request_context.lifespan_context
    result = await app_context.rag_retrieval.search(request)
    if debate_id is not None:
        for passage in result.evidence:
            app_context.source_log.record(
                debate_id,
                passage.url,
                passage.text,
                find_injection_attempts(passage.text),
            )
    return result

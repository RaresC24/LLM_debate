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

Limit = Annotated[int, Field(ge=1, le=20)]


async def retrieve_evidence(
    context: Context[AppContext],
    query: QueryText,
    motion: str | None = None,
    domain: str | None = None,
    method: Method = Method.RERANK,
    limit: Limit = DEFAULT_RESULTS,
) -> SearchResult:
    """Retrieve cited passages from the evidence corpus for a claim or question."""
    request = SearchRequest(
        query=query,
        method=method,
        limit=limit,
        filters=SearchFilters(motion=motion, domain=domain),
    )
    return await context.request_context.lifespan_context.rag_retrieval.search(request)


async def factcheck_lookup(
    context: Context[AppContext],
    query: QueryText,
    domain: str | None = None,
    limit: Limit = DEFAULT_RESULTS,
) -> SearchResult:
    """Find relevant professional fact-checks with their quotes and recorded rating."""
    request = SearchRequest(
        query=query,
        corpus=Corpus.FACTCHECKS,
        limit=limit,
        filters=SearchFilters(domain=domain),
    )
    return await context.request_context.lifespan_context.rag_retrieval.search(request)

from typing import Annotated

from mcp.server.mcpserver import Context
from pydantic import Field

from arena.app_context import AppContext
from arena.models.evidence import EvidenceModel, FactCheckModel

MAX_RESULTS_LIMIT = 10


async def retrieve_evidence(
    query: Annotated[str, Field(min_length=3, description="What to look for")],
    motion_id: Annotated[
        str, Field(min_length=1, description="Motion whose evidence is searched")
    ],
    context: Context[AppContext],
    max_results: Annotated[
        int, Field(ge=1, le=MAX_RESULTS_LIMIT, description="Most passages to return")
    ] = 5,
) -> list[EvidenceModel]:
    """
    Search the local evidence collected for this motion. Cheap: try it before the web.

    Returns passages word for word, each with its page address, title and date, best
    match first. An empty list means the local evidence doesn't cover the query:
    rewrite the query or search the web.
    """
    backends = context.request_context.lifespan_context.debate_tool_backends
    return await backends.evidence_retriever.retrieve(query, motion_id, max_results)


async def factcheck_lookup(
    claim: Annotated[str, Field(min_length=3, description="The claim to look up")],
    context: Context[AppContext],
    max_results: Annotated[
        int, Field(ge=1, le=MAX_RESULTS_LIMIT, description="Most fact checks to return")
    ] = 3,
) -> list[FactCheckModel]:
    """
    Find professional fact checks of claims close to this one.

    Returns each fact check's claim, rating, publisher and address. Compare the
    claims before reusing a rating: a close claim is not always the same claim.
    """
    backends = context.request_context.lifespan_context.debate_tool_backends
    return await backends.factcheck_searcher.lookup(claim, max_results)

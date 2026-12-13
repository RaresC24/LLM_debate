from typing import Annotated

from mcp.server.mcpserver import Context
from pydantic import Field

from arena.app_context import AppContext
from arena.models.claim import ClaimModel


async def extract_claims(
    turn_id: Annotated[str, Field(min_length=1, description="Id of the debate turn")],
    text: Annotated[str, Field(min_length=1, description="What the debater said")],
    context: Context[AppContext],
) -> list[ClaimModel]:
    """
    Split a debate turn into the claims worth checking: at most 4, most checkable
    first (numbers and named sources).

    Opinions are left out; predictions are kept but can only end Unverifiable.
    """
    backends = context.request_context.lifespan_context.debate_tool_backends
    return await backends.claim_extractor.extract(turn_id, text)

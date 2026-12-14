from mcp.server.mcpserver import Context

from arena.app_context import AppContext
from arena.models.health import HealthResponseModel


async def check_health(context: Context[AppContext]) -> HealthResponseModel:
    """
    Check that the debate tools can reach their database and evidence store.

    Call it when other tools fail with an unavailable store, to see whether the
    server is up. Returns the app's name and version.
    """
    app_context = context.request_context.lifespan_context
    return await app_context.build_health_service().check_health()

from contextlib import AsyncExitStack
from typing import Any

from pydantic import ValidationError

from arena.config.logging import get_logger
from arena.web.models.search import SearchProviderName, SearchResultModel
from arena.web.models.tavily_search import TavilySearchAnswerModel
from arena.web.search_providers.mcp_search_provider import (
    McpSearchProvider,
    McpServerTarget,
)

logger = get_logger(__name__)

TAVILY_MCP_SERVER_URL = "https://mcp.tavily.com/mcp/"
TAVILY_SEARCH_TOOL_NAME = "tavily_search"
# The tool refuses `max_results` outside 5-20; fewer are cut after the answer.
TAVILY_MIN_RESULT_COUNT = 5
TAVILY_MAX_RESULT_COUNT = 20


class TavilySearchProvider(McpSearchProvider):
    """
    Searches Tavily through its hosted MCP server, whose search tool answers with
    the Tavily API's JSON response. Created once at startup.
    """

    @property
    def provider_name(self) -> SearchProviderName:
        """Name of the provider, in results and error details."""
        return SearchProviderName.TAVILY

    async def _open_mcp_server_target(
        self, exit_stack: AsyncExitStack
    ) -> McpServerTarget:
        """Reach Tavily's hosted server with the key as a bearer token."""
        return await self._open_http_mcp_server_target(
            exit_stack,
            TAVILY_MCP_SERVER_URL,
            {"Authorization": f"Bearer {self._api_key.get_secret_value()}"},
        )

    def _get_search_tool_name(self) -> str:
        """Return the name of Tavily's web search tool."""
        return TAVILY_SEARCH_TOOL_NAME

    def _build_tool_arguments(self, query: str, result_count: int) -> dict[str, Any]:
        """Ask for the results within the 5-20 the tool accepts."""
        return {
            "query": query,
            "max_results": min(
                max(result_count, TAVILY_MIN_RESULT_COUNT), TAVILY_MAX_RESULT_COUNT
            ),
        }

    def _build_search_results(self, tool_texts: list[str]) -> list[SearchResultModel]:
        """
        Read the results out of the tool's answer, the Tavily API's JSON response.

        :raises AppException: SEARCH_PROVIDER_REQUEST_FAILED when the answer isn't
            that JSON, or a result has no URL
        """
        try:
            # The JSON comes as one text item; joined, a split one still parses.
            tavily_search_answer = TavilySearchAnswerModel.model_validate_json(
                "".join(tool_texts)
            )
        except ValidationError as error:
            logger.exception("Reading the tavily answer failed")
            raise self._build_request_failed_exception() from error
        return [
            self._build_search_result(
                tavily_search_result.title or "",
                tavily_search_result.url,
                tavily_search_result.content or "",
                rank,
            )
            for rank, tavily_search_result in enumerate(
                tavily_search_answer.results, start=1
            )
        ]

from contextlib import AsyncExitStack
from typing import Any

from mcp import StdioServerParameters
from pydantic import ValidationError

from arena.config.logging import get_logger
from arena.web.models.search import (
    BraveWebResultModel,
    SearchProviderName,
    SearchResultModel,
)
from arena.web.search_providers.mcp_search_provider import (
    McpSearchProvider,
    McpServerTarget,
)

logger = get_logger(__name__)

# Brave has no hosted MCP server: npx starts its published one, at a fixed version.
BRAVE_MCP_SERVER_COMMAND = "npx"
BRAVE_MCP_SERVER_ARGUMENTS = (
    "-y",
    "@brave/brave-search-mcp-server@2.2.0",
    "--transport",
    "stdio",
)
BRAVE_API_KEY_VARIABLE = "BRAVE_API_KEY"
BRAVE_SEARCH_TOOL_NAME = "brave_web_search"
BRAVE_MAX_RESULT_COUNT = 20
# The tool reports an empty search as an error with this one text.
BRAVE_NO_RESULTS_TEXT = "No web results found"


class BraveSearchProvider(McpSearchProvider):
    """
    Searches Brave through its MCP server, started locally with npx (Node.js), which
    answers with one JSON object per web result. Created once at startup.
    """

    @property
    def provider_name(self) -> SearchProviderName:
        """Name of the provider, in results and error details."""
        return SearchProviderName.BRAVE

    async def _open_mcp_server_target(
        self, exit_stack: AsyncExitStack
    ) -> McpServerTarget:
        """Start Brave's server as a process, with the key in its environment."""
        return StdioServerParameters(
            command=BRAVE_MCP_SERVER_COMMAND,
            args=list(BRAVE_MCP_SERVER_ARGUMENTS),
            env={BRAVE_API_KEY_VARIABLE: self._api_key.get_secret_value()},
        )

    def _get_search_tool_name(self) -> str:
        """Return the name of Brave's web search tool."""
        return BRAVE_SEARCH_TOOL_NAME

    def _build_tool_arguments(self, query: str, result_count: int) -> dict[str, Any]:
        """Ask for web results only, as plain text without highlight markup."""
        return {
            "query": query,
            "count": min(result_count, BRAVE_MAX_RESULT_COUNT),
            "result_filter": ["web"],
            "text_decorations": False,
        }

    def _build_search_results(self, tool_texts: list[str]) -> list[SearchResultModel]:
        """
        Read one web result per text item.

        :raises AppException: SEARCH_PROVIDER_REQUEST_FAILED when an item isn't a
            web result
        """
        try:
            brave_web_results = [
                BraveWebResultModel.model_validate_json(tool_text)
                for tool_text in tool_texts
            ]
        except ValidationError as error:
            logger.exception("Reading the Brave search answer failed")
            raise self._build_request_failed_exception() from error
        return [
            self._build_search_result(
                brave_web_result.title or "",
                brave_web_result.url,
                brave_web_result.description or "",
                rank,
            )
            for rank, brave_web_result in enumerate(brave_web_results, start=1)
        ]

    def _is_no_results_error(self, tool_texts: list[str]) -> bool:
        """Return whether the error answer only says the search found nothing."""
        return [tool_text.strip() for tool_text in tool_texts] == [
            BRAVE_NO_RESULTS_TEXT
        ]

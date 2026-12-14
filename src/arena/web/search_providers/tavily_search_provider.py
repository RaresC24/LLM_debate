import re
from contextlib import AsyncExitStack
from typing import Any

from arena.web.models.search import SearchProviderName, SearchResultModel
from arena.web.search_providers.mcp_search_provider import (
    McpSearchProvider,
    McpServerTarget,
)

TAVILY_MCP_SERVER_URL = "https://mcp.tavily.com/mcp/"
TAVILY_SEARCH_TOOL_NAME = "tavily_search"
# The tool refuses `max_results` outside 5-20; fewer are cut after the answer.
TAVILY_MIN_RESULT_COUNT = 5
TAVILY_MAX_RESULT_COUNT = 20
TAVILY_RESULTS_HEADING = "Detailed Results:"
# Each result starts on a new paragraph with its title, or its URL when untitled.
TAVILY_RESULT_SEPARATOR_PATTERN = re.compile(r"\n\n(?=(?:Title|URL): )")
TAVILY_FIELD_PATTERN = re.compile(
    r"^(Title|ID|URL|Content|Raw Content|Favicon): ", re.MULTILINE
)


class TavilySearchProvider(McpSearchProvider):
    """
    Searches Tavily through its hosted MCP server, which answers in labelled text
    lines (`Title:`, `URL:`, `Content:`). Created once at startup.

    The answer is free text: a snippet paragraph that starts with a label (`URL: `)
    is read as that label, which nothing in the format can tell apart.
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
        Read the results listed after the `Detailed Results:` heading.

        :raises AppException: SEARCH_PROVIDER_REQUEST_FAILED when the answer has no
            such heading, or text after it without a result
        """
        answer_text = "\n\n".join(tool_texts)
        _, heading, results_text = answer_text.partition(TAVILY_RESULTS_HEADING)
        search_results = self._build_tavily_results(results_text)
        self._raise_when_answer_unreadable(
            results_text if heading else answer_text, search_results
        )
        return search_results

    def _build_tavily_results(self, results_text: str) -> list[SearchResultModel]:
        """Read one result per paragraph that starts with a title or a URL."""
        labelled_results = [
            self._build_labelled_fields(result_text, TAVILY_FIELD_PATTERN)
            for result_text in TAVILY_RESULT_SEPARATOR_PATTERN.split(results_text)
        ]
        return [
            self._build_search_result(
                labelled_result.get("Title", ""),
                labelled_result["URL"],
                labelled_result.get("Content", ""),
                rank,
            )
            for rank, labelled_result in enumerate(
                (result for result in labelled_results if result.get("URL")), start=1
            )
        ]

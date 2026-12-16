import re
from contextlib import AsyncExitStack
from typing import Any

from arena.web.models.search import SearchProviderName, SearchResultModel
from arena.web.search_providers.mcp_search_provider import (
    McpSearchProvider,
    McpServerTarget,
)

EXA_MCP_SERVER_URL = "https://mcp.exa.ai/mcp"
EXA_API_KEY_HEADER = "x-api-key"
EXA_SEARCH_TOOL_NAME = "web_search_exa"
EXA_RESULT_SEPARATOR = "\n\n---\n\n"
# `Highlights:` puts its text on the next lines; the other labels on the same line.
EXA_FIELD_PATTERN = re.compile(
    r"^(Title|URL|Published|Author|Highlights|Text):[ \n]", re.MULTILINE
)
# Exa writes this for a title or date it doesn't know.
EXA_MISSING_VALUE = "N/A"
# The whole answer of a search that found nothing starts with this.
EXA_NO_RESULTS_TEXT = "No search results found"


class ExaSearchProvider(McpSearchProvider):
    """
    Searches Exa through its hosted MCP server, which answers in labelled text
    lines (`Title:`, `URL:`, `Highlights:`), one result per `---` block. Created once
    at startup.

    The answer is free text: a highlight line that starts with a label (`Text: `)
    is read as that label, which nothing in the format can tell apart.
    """

    @property
    def provider_name(self) -> SearchProviderName:
        """Name of the provider, in results and error details."""
        return SearchProviderName.EXA

    async def _open_mcp_server_target(
        self, exit_stack: AsyncExitStack
    ) -> McpServerTarget:
        """Reach Exa's hosted server with the key in its API key header."""
        return await self._open_http_mcp_server_target(
            exit_stack,
            EXA_MCP_SERVER_URL,
            {EXA_API_KEY_HEADER: self._api_key.get_secret_value()},
        )

    def _get_search_tool_name(self) -> str:
        """Return the name of Exa's web search tool."""
        return EXA_SEARCH_TOOL_NAME

    def _build_tool_arguments(self, query: str, result_count: int) -> dict[str, Any]:
        """Ask for as many results as wanted."""
        return {"query": query, "numResults": result_count}

    def _build_search_results(self, tool_texts: list[str]) -> list[SearchResultModel]:
        """
        Read one result per block; the snippet is its highlights or its text.

        :raises AppException: SEARCH_PROVIDER_REQUEST_FAILED when the answer has
            text but no result and doesn't say that nothing was found
        """
        answer_text = EXA_RESULT_SEPARATOR.join(tool_texts)
        if answer_text.strip().startswith(EXA_NO_RESULTS_TEXT):
            return []
        search_results = self._build_exa_results(answer_text)
        self._raise_when_answer_unreadable(answer_text, search_results)
        return search_results

    def _build_exa_results(self, answer_text: str) -> list[SearchResultModel]:
        """Read the blocks that have a URL, ranked in their order."""
        labelled_results = [
            self._build_labelled_fields(result_text, EXA_FIELD_PATTERN)
            for result_text in answer_text.split(EXA_RESULT_SEPARATOR)
        ]
        return [
            self._build_search_result(
                self._get_known_value(labelled_result.get("Title", "")),
                labelled_result["URL"],
                labelled_result.get("Highlights") or labelled_result.get("Text", ""),
                rank,
            )
            for rank, labelled_result in enumerate(
                (result for result in labelled_results if result.get("URL")), start=1
            )
        ]

    @staticmethod
    def _get_known_value(value: str) -> str:
        """Return the value, or an empty one where Exa wrote `N/A`."""
        return "" if value == EXA_MISSING_VALUE else value

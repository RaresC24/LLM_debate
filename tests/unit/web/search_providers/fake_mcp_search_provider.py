from contextlib import AsyncExitStack
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent
from pydantic import SecretStr

from arena.web.models.search import SearchProviderName, SearchResultModel
from arena.web.search_providers.mcp_search_provider import (
    McpSearchProvider,
    McpServerTarget,
)

FAKE_SEARCH_TOOL_NAME = "fake_search"


def build_tool_answer(*tool_texts: str, is_error: bool = False) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=tool_text) for tool_text in tool_texts],
        is_error=is_error,
    )


class FakeMcpSearchProvider(McpSearchProvider):
    """Reads one URL per text item from an in-memory MCP server."""

    def __init__(self, fake_mcp_server: MCPServer) -> None:
        super().__init__(SecretStr("fake-key"))
        self._fake_mcp_server = fake_mcp_server

    @property
    def provider_name(self) -> SearchProviderName:
        return SearchProviderName.EXA

    async def _open_mcp_server_target(
        self, exit_stack: AsyncExitStack
    ) -> McpServerTarget:
        return self._fake_mcp_server  # pyright: ignore[reportReturnType] -- in-memory server for tests

    def _get_search_tool_name(self) -> str:
        return FAKE_SEARCH_TOOL_NAME

    def _build_tool_arguments(self, query: str, result_count: int) -> dict[str, Any]:
        return {"query": query, "count": result_count}

    def _build_search_results(self, tool_texts: list[str]) -> list[SearchResultModel]:
        return [
            self._build_search_result("Title", tool_text, "Snippet", rank)
            for rank, tool_text in enumerate(tool_texts, start=1)
        ]

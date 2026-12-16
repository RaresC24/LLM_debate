import asyncio
from unittest.mock import patch

import pytest
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.web.models.search import SearchProviderName
from tests.unit.web.search_providers.fake_mcp_search_provider import (
    FAKE_SEARCH_TOOL_NAME,
    FakeMcpSearchProvider,
    build_tool_answer,
)

SEARCH_TIMEOUT_PATH = (
    "arena.web.search_providers.mcp_search_provider.MCP_SEARCH_TIMEOUT_SECONDS"
)


def build_fake_mcp_server(
    tool_answer: CallToolResult, received_arguments: list[tuple[str, int]]
) -> MCPServer:
    fake_mcp_server = MCPServer("fake-search")

    @fake_mcp_server.tool(name=FAKE_SEARCH_TOOL_NAME)
    async def fake_search(query: str, count: int) -> CallToolResult:
        received_arguments.append((query, count))
        return tool_answer

    return fake_mcp_server


class TestMcpSearchProvider:
    @pytest.mark.asyncio
    async def test_find_search_results_calls_the_tool_and_keeps_the_best_results(
        self,
    ) -> None:
        received_arguments: list[tuple[str, int]] = []
        fake_mcp_server = build_fake_mcp_server(
            build_tool_answer(
                "https://a.test/1", "https://a.test/2", "https://a.test/3"
            ),
            received_arguments,
        )

        search_results = await FakeMcpSearchProvider(
            fake_mcp_server
        ).find_search_results("nuclear power", 2)

        assert received_arguments == [("nuclear power", 2)]
        assert [
            (result.source_url, result.rank, result.provider_name)
            for result in search_results
        ] == [
            ("https://a.test/1", 1, SearchProviderName.EXA),
            ("https://a.test/2", 2, SearchProviderName.EXA),
        ]

    @pytest.mark.asyncio
    async def test_find_search_results_raises_when_the_tool_answers_an_error(
        self,
    ) -> None:
        fake_mcp_server = build_fake_mcp_server(
            build_tool_answer("Rate limit exceeded", is_error=True), []
        )

        with pytest.raises(AppException) as error:
            await FakeMcpSearchProvider(fake_mcp_server).find_search_results("q", 5)

        assert error.value.error_code is AppErrorCode.SEARCH_PROVIDER_REQUEST_FAILED
        assert error.value.details == [{"provider_name": "exa"}]

    @pytest.mark.asyncio
    async def test_find_search_results_raises_when_the_server_cannot_be_reached(
        self,
    ) -> None:
        search_provider = FakeMcpSearchProvider(MCPServer("fake-search"))

        with (
            patch.object(
                search_provider,
                "_open_mcp_server_target",
                side_effect=OSError("connection refused"),
            ),
            pytest.raises(AppException) as error,
        ):
            await search_provider.find_search_results("q", 5)

        assert error.value.error_code is AppErrorCode.SEARCH_PROVIDER_REQUEST_FAILED
        assert isinstance(error.value.__cause__, OSError)

    @pytest.mark.asyncio
    async def test_find_search_results_raises_when_the_server_has_no_such_tool(
        self,
    ) -> None:
        with pytest.raises(AppException) as error:
            await FakeMcpSearchProvider(MCPServer("fake-search")).find_search_results(
                "q", 5
            )

        assert error.value.error_code is AppErrorCode.SEARCH_PROVIDER_REQUEST_FAILED

    @pytest.mark.asyncio
    async def test_find_search_results_raises_when_the_search_takes_too_long(
        self,
    ) -> None:
        fake_mcp_server = MCPServer("fake-search")

        @fake_mcp_server.tool(name=FAKE_SEARCH_TOOL_NAME)
        async def slow_search(query: str, count: int) -> str:
            await asyncio.sleep(10)
            return "https://a.test/1"

        with (
            patch(SEARCH_TIMEOUT_PATH, 0.05),
            pytest.raises(AppException) as error,
        ):
            await FakeMcpSearchProvider(fake_mcp_server).find_search_results("q", 5)

        assert error.value.error_code is AppErrorCode.SEARCH_PROVIDER_REQUEST_FAILED
        assert isinstance(error.value.__cause__, TimeoutError)

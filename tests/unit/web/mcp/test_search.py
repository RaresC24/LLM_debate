from unittest.mock import AsyncMock, MagicMock

import pytest
from mcp import Client
from mcp.types import TextContent

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.mcp.server import DebateToolsServer
from arena.web.constants.web_constants import WEB_SEARCH_MAX_QUERY_CHARS
from arena.web.mcp.search import (
    WEB_SEARCH_DEFAULT_RESULT_COUNT,
    WEB_SEARCH_MAX_RESULT_COUNT,
)
from arena.web.services.search import SearchService
from tests.unit.web.web_builders import build_search_result

WEB_SEARCH_TOOL = "web_search"
QUERY = "nuclear energy emissions"


class TestWebSearchTool:
    @pytest.fixture
    def search_service_mock(self) -> AsyncMock:
        search_service_mock = AsyncMock(spec=SearchService)
        search_service_mock.find_search_results.return_value = [
            build_search_result("https://news.test/article")
        ]
        return search_service_mock

    @pytest.fixture
    def debate_tools_server(self, search_service_mock: AsyncMock) -> DebateToolsServer:
        app_context_mock = MagicMock()
        app_context_mock.build_search_service.return_value = search_service_mock
        return DebateToolsServer(app_context_mock)

    @pytest.mark.asyncio
    async def test_web_search_returns_the_search_results(
        self, debate_tools_server: DebateToolsServer, search_service_mock: AsyncMock
    ) -> None:
        async with Client(debate_tools_server.mcp_server) as client:
            call_tool_result = await client.call_tool(
                WEB_SEARCH_TOOL, {"query": QUERY, "result_count": 3}
            )

        assert not call_tool_result.is_error
        assert call_tool_result.structured_content is not None
        (search_result,) = call_tool_result.structured_content["search_results"]
        assert search_result["source_url"] == "https://news.test/article"
        search_service_mock.find_search_results.assert_awaited_once_with(QUERY, 3)

    @pytest.mark.asyncio
    async def test_web_search_asks_for_the_default_count_when_none_is_given(
        self, debate_tools_server: DebateToolsServer, search_service_mock: AsyncMock
    ) -> None:
        async with Client(debate_tools_server.mcp_server) as client:
            await client.call_tool(WEB_SEARCH_TOOL, {"query": QUERY})

        search_service_mock.find_search_results.assert_awaited_once_with(
            QUERY, WEB_SEARCH_DEFAULT_RESULT_COUNT
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "arguments",
        [
            {"query": ""},
            {"query": "x" * (WEB_SEARCH_MAX_QUERY_CHARS + 1)},
            {"query": QUERY, "result_count": 0},
            {"query": QUERY, "result_count": WEB_SEARCH_MAX_RESULT_COUNT + 1},
            {"result_count": 3},
        ],
    )
    async def test_web_search_refuses_invalid_arguments_before_searching(
        self,
        debate_tools_server: DebateToolsServer,
        search_service_mock: AsyncMock,
        arguments: dict[str, object],
    ) -> None:
        async with Client(debate_tools_server.mcp_server) as client:
            call_tool_result = await client.call_tool(WEB_SEARCH_TOOL, arguments)

        assert call_tool_result.is_error
        search_service_mock.find_search_results.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error_code",
        [
            AppErrorCode.SEARCH_PROVIDER_REQUEST_FAILED,
            AppErrorCode.WEB_CACHE_MISS_IN_FROZEN_MODE,
            AppErrorCode.DATABASE_QUERY_FAILED,
        ],
    )
    async def test_web_search_returns_the_error_code_when_the_search_fails(
        self,
        debate_tools_server: DebateToolsServer,
        search_service_mock: AsyncMock,
        error_code: AppErrorCode,
    ) -> None:
        search_service_mock.find_search_results.side_effect = AppException(
            error_code, details=[{"provider_name": "duckduckgo"}]
        )

        async with Client(debate_tools_server.mcp_server) as client:
            call_tool_result = await client.call_tool(WEB_SEARCH_TOOL, {"query": QUERY})

        assert call_tool_result.is_error
        assert isinstance(call_tool_result.content[0], TextContent)
        assert f"{error_code.name} ({error_code.code})" in (
            call_tool_result.content[0].text
        )

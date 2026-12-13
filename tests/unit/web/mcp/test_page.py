from unittest.mock import AsyncMock, MagicMock

import pytest
from mcp import Client
from mcp.types import TextContent

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.mcp.server import DebateToolsServer
from arena.web.mcp.page import FETCH_PAGE_MAX_URL_CHARS
from arena.web.models.page import FETCH_PAGE_MAX_TEXT_CHARS
from arena.web.services.page import PageService
from tests.unit.web.web_builders import build_page

FETCH_PAGE_TOOL = "fetch_page"
SOURCE_URL = "https://news.test/nuclear"


class TestFetchPageTool:
    @pytest.fixture
    def page_service_mock(self) -> AsyncMock:
        page_service_mock = AsyncMock(spec=PageService)
        page_service_mock.fetch_page.return_value = build_page(SOURCE_URL)
        return page_service_mock

    @pytest.fixture
    def debate_tools_server(self, page_service_mock: AsyncMock) -> DebateToolsServer:
        app_context_mock = MagicMock()
        app_context_mock.build_page_service.return_value = page_service_mock
        return DebateToolsServer(app_context_mock)

    @pytest.mark.asyncio
    async def test_fetch_page_returns_the_page_text_and_metadata(
        self, debate_tools_server: DebateToolsServer, page_service_mock: AsyncMock
    ) -> None:
        async with Client(debate_tools_server.mcp_server) as client:
            call_tool_result = await client.call_tool(
                FETCH_PAGE_TOOL, {"source_url": SOURCE_URL}
            )

        assert not call_tool_result.is_error
        assert call_tool_result.structured_content == {
            "source_url": SOURCE_URL,
            "title": "Nuclear power in France",
            "published_on": "2024-03-05",
            "text": "Nuclear output rose in 2022.",
            "is_text_truncated": False,
        }
        page_service_mock.fetch_page.assert_awaited_once_with(SOURCE_URL)

    @pytest.mark.asyncio
    async def test_fetch_page_cuts_a_long_text_and_says_so(
        self, debate_tools_server: DebateToolsServer, page_service_mock: AsyncMock
    ) -> None:
        page_service_mock.fetch_page.return_value = build_page(
            SOURCE_URL, text="x" * (FETCH_PAGE_MAX_TEXT_CHARS + 1)
        )

        async with Client(debate_tools_server.mcp_server) as client:
            call_tool_result = await client.call_tool(
                FETCH_PAGE_TOOL, {"source_url": SOURCE_URL}
            )

        assert call_tool_result.structured_content is not None
        assert len(call_tool_result.structured_content["text"]) == (
            FETCH_PAGE_MAX_TEXT_CHARS
        )
        assert call_tool_result.structured_content["is_text_truncated"] is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "arguments",
        [{}, {"source_url": ""}, {"source_url": "x" * (FETCH_PAGE_MAX_URL_CHARS + 1)}],
    )
    async def test_fetch_page_refuses_invalid_arguments_before_fetching(
        self,
        debate_tools_server: DebateToolsServer,
        page_service_mock: AsyncMock,
        arguments: dict[str, object],
    ) -> None:
        async with Client(debate_tools_server.mcp_server) as client:
            call_tool_result = await client.call_tool(FETCH_PAGE_TOOL, arguments)

        assert call_tool_result.is_error
        page_service_mock.fetch_page.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error_code",
        [
            AppErrorCode.PAGE_URL_NOT_ALLOWED,
            AppErrorCode.PAGE_BLOCKED_BY_ROBOTS,
            AppErrorCode.PAGE_CONTENT_UNSUPPORTED,
            AppErrorCode.PAGE_TEXT_NOT_FOUND,
            AppErrorCode.WEB_CACHE_MISS_IN_FROZEN_MODE,
            AppErrorCode.EXTERNAL_REQUEST_FAILED,
            AppErrorCode.DATABASE_QUERY_FAILED,
        ],
    )
    async def test_fetch_page_returns_the_error_code_when_the_page_fails(
        self,
        debate_tools_server: DebateToolsServer,
        page_service_mock: AsyncMock,
        error_code: AppErrorCode,
    ) -> None:
        page_service_mock.fetch_page.side_effect = AppException(
            error_code, details=[{"url": SOURCE_URL}]
        )

        async with Client(debate_tools_server.mcp_server) as client:
            call_tool_result = await client.call_tool(
                FETCH_PAGE_TOOL, {"source_url": SOURCE_URL}
            )

        assert call_tool_result.is_error
        assert isinstance(call_tool_result.content[0], TextContent)
        assert f"{error_code.name} ({error_code.code})" in (
            call_tool_result.content[0].text
        )
        assert SOURCE_URL in call_tool_result.content[0].text

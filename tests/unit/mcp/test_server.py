from unittest.mock import AsyncMock, MagicMock

import pytest
from mcp import Client
from mcp.types import TextContent

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.mcp.server import DebateToolsServer
from arena.models.health import HealthResponseModel

CHECK_HEALTH_TOOL = "check_health"


class TestDebateToolsServer:
    @pytest.fixture
    def health_service_mock(self) -> AsyncMock:
        health_service_mock = AsyncMock()
        health_service_mock.check_health.return_value = HealthResponseModel(
            name="arena-test", version="1.2.3"
        )
        return health_service_mock

    @pytest.fixture
    def debate_tools_server(self, health_service_mock: AsyncMock) -> DebateToolsServer:
        app_context_mock = MagicMock()
        app_context_mock.build_health_service.return_value = health_service_mock
        return DebateToolsServer(app_context_mock)

    @staticmethod
    def _get_text(content: list[object]) -> str:
        assert isinstance(content[0], TextContent)
        return content[0].text

    @pytest.mark.asyncio
    async def test_lists_tools_with_their_description_and_no_context_argument(
        self, debate_tools_server: DebateToolsServer
    ) -> None:
        async with Client(debate_tools_server.mcp_server) as client:
            list_tools_result = await client.list_tools()

        check_health_tool = next(
            tool for tool in list_tools_result.tools if tool.name == CHECK_HEALTH_TOOL
        )
        assert check_health_tool.description is not None
        assert check_health_tool.description.startswith("Check that the debate tools")
        assert check_health_tool.input_schema["properties"] == {}

    @pytest.mark.asyncio
    async def test_check_health_returns_the_service_answer(
        self, debate_tools_server: DebateToolsServer
    ) -> None:
        async with Client(debate_tools_server.mcp_server) as client:
            call_tool_result = await client.call_tool(CHECK_HEALTH_TOOL, {})

        assert not call_tool_result.is_error
        assert call_tool_result.structured_content == {
            "name": "arena-test",
            "version": "1.2.3",
        }

    @pytest.mark.asyncio
    async def test_tool_returns_the_error_code_when_the_service_raises(
        self, debate_tools_server: DebateToolsServer, health_service_mock: AsyncMock
    ) -> None:
        health_service_mock.check_health.side_effect = AppException(
            AppErrorCode.VECTOR_STORE_UNAVAILABLE, details=[{"url": "qdrant"}]
        )

        async with Client(debate_tools_server.mcp_server) as client:
            call_tool_result = await client.call_tool(CHECK_HEALTH_TOOL, {})

        assert call_tool_result.is_error
        error_text = self._get_text(list(call_tool_result.content))
        assert "VECTOR_STORE_UNAVAILABLE (12000)" in error_text
        assert '[{"url": "qdrant"}]' in error_text

    @pytest.mark.asyncio
    async def test_tool_returns_internal_error_when_the_service_crashes(
        self, debate_tools_server: DebateToolsServer, health_service_mock: AsyncMock
    ) -> None:
        health_service_mock.check_health.side_effect = RuntimeError("secret detail")

        async with Client(debate_tools_server.mcp_server) as client:
            call_tool_result = await client.call_tool(CHECK_HEALTH_TOOL, {})

        assert call_tool_result.is_error
        error_text = self._get_text(list(call_tool_result.content))
        assert "INTERNAL_ERROR (10000)" in error_text
        assert "secret detail" not in error_text

from argparse import Namespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from arena.cli.mcp_server import McpServerCommand

DEBATE_TOOLS_SERVER_PATH = "arena.cli.mcp_server.DebateToolsServer"


class TestMcpServerCommand:
    @pytest.mark.asyncio
    async def test_execute_serves_the_tools_over_stdio(self) -> None:
        app_context_mock = MagicMock()

        with patch(DEBATE_TOOLS_SERVER_PATH) as debate_tools_server_class_mock:
            debate_tools_server_class_mock.return_value.serve_stdio = AsyncMock()
            await McpServerCommand().execute(app_context_mock, Namespace())

        debate_tools_server_class_mock.assert_called_once_with(app_context_mock)
        debate_tools_server_class_mock.return_value.serve_stdio.assert_awaited_once()

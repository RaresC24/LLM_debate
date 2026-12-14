from argparse import ArgumentParser, Namespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from arena.cli.mcp_server import McpServerCommand, McpTransport
from arena.models.policy import AgentRole

DEBATE_TOOLS_SERVER_PATH = "arena.cli.mcp_server.DebateToolsServer"


class TestMcpServerCommand:
    @staticmethod
    def _parse(arguments: list[str]) -> Namespace:
        argument_parser = ArgumentParser()
        McpServerCommand().add_arguments(argument_parser)
        return argument_parser.parse_args(arguments)

    def test_arguments_default_to_stdio_on_localhost(self) -> None:
        parsed_arguments = self._parse([])

        assert parsed_arguments.transport is McpTransport.STDIO
        assert parsed_arguments.host == "127.0.0.1"
        assert parsed_arguments.port == 8000
        assert parsed_arguments.role is None

    @pytest.mark.asyncio
    async def test_execute_serves_the_tools_over_stdio(self) -> None:
        app_context_mock = MagicMock()

        with patch(DEBATE_TOOLS_SERVER_PATH) as debate_tools_server_class_mock:
            debate_tools_server_class_mock.return_value.serve_stdio = AsyncMock()
            await McpServerCommand().execute(app_context_mock, self._parse([]))

        debate_tools_server_class_mock.assert_called_once_with(app_context_mock, None)
        debate_tools_server_class_mock.return_value.serve_stdio.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_execute_serves_the_tools_over_http_where_asked(self) -> None:
        parsed_arguments = self._parse(["--transport", "http", "--port", "9100"])

        with patch(DEBATE_TOOLS_SERVER_PATH) as debate_tools_server_class_mock:
            debate_tools_server = debate_tools_server_class_mock.return_value
            debate_tools_server.serve_http = AsyncMock()
            debate_tools_server.serve_stdio = AsyncMock()
            await McpServerCommand().execute(MagicMock(), parsed_arguments)

        debate_tools_server.serve_http.assert_awaited_once_with("127.0.0.1", 9100)
        debate_tools_server.serve_stdio.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_execute_gives_the_server_the_default_role(self) -> None:
        app_context_mock = MagicMock()

        with patch(DEBATE_TOOLS_SERVER_PATH) as debate_tools_server_class_mock:
            debate_tools_server_class_mock.return_value.serve_stdio = AsyncMock()
            await McpServerCommand().execute(
                app_context_mock, self._parse(["--role", "verifier"])
            )

        debate_tools_server_class_mock.assert_called_once_with(
            app_context_mock, AgentRole.VERIFIER
        )

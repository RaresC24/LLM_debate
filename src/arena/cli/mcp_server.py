from argparse import ArgumentParser, Namespace

from arena.app_context import AppContext
from arena.cli.command import Command
from arena.config.logging import get_logger
from arena.mcp.server import DebateToolsServer

logger = get_logger(__name__)


class McpServerCommand(Command):
    """`mcp-server`: serve the `debate-tools` MCP server over stdio."""

    @property
    def name(self) -> str:
        """Name typed on the command line."""
        return "mcp-server"

    @property
    def help_text(self) -> str:
        """One line telling the user what the command does."""
        return "Serve the debate-tools MCP server over stdin and stdout"

    def add_arguments(self, argument_parser: ArgumentParser) -> None:
        """
        Take no arguments.

        :param argument_parser: The command's parser
        """

    async def execute(self, app_context: AppContext, arguments: Namespace) -> None:
        """
        Serve the tools until the client disconnects.

        :param app_context: Open context whose services the tools call
        :param arguments: The parsed arguments (none)
        """
        logger.info("Serving the debate tools over stdio")
        await DebateToolsServer(app_context).serve_stdio()

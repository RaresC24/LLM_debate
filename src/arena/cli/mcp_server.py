from argparse import ArgumentParser, Namespace
from enum import StrEnum

from arena.app_context import AppContext
from arena.cli.command import Command
from arena.config.logging import get_logger
from arena.mcp.server import MCP_HTTP_PATH, DebateToolsServer
from arena.models.policy import AgentRole

logger = get_logger(__name__)

MCP_DEFAULT_HOST = "127.0.0.1"
MCP_DEFAULT_PORT = 8000


class McpTransport(StrEnum):
    """How MCP clients reach the server."""

    STDIO = "stdio"
    HTTP = "http"


class McpServerCommand(Command):
    """`mcp-server`: serve the `debate-tools` MCP server over stdio or HTTP."""

    @property
    def name(self) -> str:
        """Name typed on the command line."""
        return "mcp-server"

    @property
    def help_text(self) -> str:
        """One line telling the user what the command does."""
        return "Serve the debate-tools MCP server over stdio or HTTP"

    def add_arguments(self, argument_parser: ArgumentParser) -> None:
        """
        Take the transport, where to listen for HTTP, and the default role.

        :param argument_parser: The command's parser
        """
        argument_parser.add_argument(
            "--transport",
            type=McpTransport,
            choices=list(McpTransport),
            default=McpTransport.STDIO,
            help="stdio for one client that starts the server, "
            "http for several clients (default: stdio)",
        )
        argument_parser.add_argument(
            "--host",
            default=MCP_DEFAULT_HOST,
            help=f"HTTP only: interface to listen on (default: {MCP_DEFAULT_HOST})",
        )
        argument_parser.add_argument(
            "--port",
            type=int,
            default=MCP_DEFAULT_PORT,
            help=f"HTTP only: port to listen on (default: {MCP_DEFAULT_PORT})",
        )
        argument_parser.add_argument(
            "--role",
            type=AgentRole,
            choices=list(AgentRole),
            default=None,
            help="role of a client that names none: the stdio client, or an HTTP "
            "client without the X-Debate-Role header (default: none, so only "
            "check_health is allowed)",
        )

    async def execute(self, app_context: AppContext, arguments: Namespace) -> None:
        """
        Serve the tools until the client disconnects or the process is stopped.

        :param app_context: Open context whose services the tools call
        :param arguments: The parsed arguments: transport, host, port and role
        """
        debate_tools_server = DebateToolsServer(app_context, arguments.role)
        if arguments.transport is McpTransport.HTTP:
            logger.info(
                "Serving the debate tools at http://{}:{}{}",
                arguments.host,
                arguments.port,
                MCP_HTTP_PATH,
            )
            await debate_tools_server.serve_http(arguments.host, arguments.port)
            return
        logger.info("Serving the debate tools over stdio")
        await debate_tools_server.serve_stdio()

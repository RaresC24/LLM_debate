import functools
import inspect
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from arena.app_context import AppContext
from arena.config.logging import get_logger
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.mcp import claims, evidence, health, ledger, web

logger = get_logger(__name__)

MCP_SERVER_NAME = "debate-tools"
MCP_HTTP_PATH = "/mcp"


class DebateToolsServer:
    """
    The `debate-tools` MCP server: every tool the agents may call.

    Built once around an open `AppContext`, which tool handlers reach through the
    request context; whoever opened the context closes it after the server stops.
    """

    def __init__(self, app_context: AppContext) -> None:
        """
        :param app_context: Open context whose services the tools call
        """
        self._app_context = app_context
        self._mcp_server: MCPServer[AppContext] = MCPServer(
            MCP_SERVER_NAME, lifespan=self._open_lifespan
        )
        for tool_handler in (
            health.check_health,
            evidence.retrieve_evidence,
            evidence.factcheck_lookup,
            web.web_search,
            web.fetch_page,
            web.ingest,
            claims.extract_claims,
            ledger.ledger_lookup,
            ledger.ledger_add,
            ledger.ledger_update,
            ledger.get_ledger,
        ):
            self._add_tool(tool_handler)

    @property
    def mcp_server(self) -> MCPServer[AppContext]:
        """The SDK server, for transports and in-memory test clients."""
        return self._mcp_server

    async def serve_stdio(self) -> None:
        """
        Serve the tools over stdin and stdout until the client disconnects.

        Stdout carries the protocol, which is why the app logs to stderr.
        """
        await self._mcp_server.run_stdio_async()

    async def serve_http(self, host: str, port: int) -> None:
        """
        Serve the tools over streamable HTTP at `/mcp` until the process is stopped.

        Several clients, e.g. the debaters, the verifier and the judge, can connect
        at once.

        :param host: Interface to listen on; 127.0.0.1 keeps the server local
        :param port: TCP port to listen on
        """
        await self._mcp_server.run_streamable_http_async(
            host=host, port=port, streamable_http_path=MCP_HTTP_PATH
        )

    @asynccontextmanager
    async def _open_lifespan(
        self, mcp_server: MCPServer[AppContext]
    ) -> AsyncIterator[AppContext]:
        """Hand the already open context to every tool call."""
        yield self._app_context

    def _add_tool(self, tool_handler: Callable[..., Awaitable[Any]]) -> None:
        """
        Register a tool handler, turning whatever it raises into a tool error the
        agent can read: an `AppException` keeps its code, anything else becomes
        INTERNAL_ERROR, logged with its traceback.

        :param tool_handler: Module-level handler; its signature and docstring
            become the tool's input schema and description
        """

        @functools.wraps(tool_handler)
        async def handle_tool_call(*args: Any, **kwargs: Any) -> Any:
            try:
                return await tool_handler(*args, **kwargs)
            except AppException as app_exception:
                raise ToolError(
                    self._build_tool_error_message(
                        app_exception.error_code, app_exception.details
                    )
                ) from app_exception
            except Exception as error:
                logger.exception("Tool {} failed unexpectedly", tool_handler.__name__)
                raise ToolError(
                    self._build_tool_error_message(AppErrorCode.INTERNAL_ERROR, None)
                ) from error

        self._mcp_server.add_tool(
            handle_tool_call, description=inspect.getdoc(tool_handler)
        )

    @staticmethod
    def _build_tool_error_message(
        error_code: AppErrorCode, details: list[dict[str, Any]] | None
    ) -> str:
        """
        Build the text an agent reads for a failed tool call, the one error shape of
        the server: code name, number, message and details.
        """
        tool_error_message = (
            f"{error_code.name} ({error_code.code}): {error_code.message}"
        )
        if details:
            tool_error_message += f" {json.dumps(details)}"
        return tool_error_message

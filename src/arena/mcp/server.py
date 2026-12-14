import functools
import inspect
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from arena.app_context import AppContext
from arena.config.logging import get_logger
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.mcp import claims, evidence, health, ledger, web
from arena.models.policy import AgentRole, AuditOutcome

logger = get_logger(__name__)

MCP_SERVER_NAME = "debate-tools"
MCP_HTTP_PATH = "/mcp"
# HTTP clients name their role in this header; the host sets it, not the model.
MCP_ROLE_HEADER = "x-debate-role"
POLICY_ERROR_CODES = frozenset(
    {
        AppErrorCode.TOOL_NOT_ALLOWED,
        AppErrorCode.ROLE_UNKNOWN,
        AppErrorCode.WRITE_TOKEN_INVALID,
    }
)


class DebateToolsServer:
    """
    The `debate-tools` MCP server: every tool the agents may call.

    Built once around an open `AppContext`, which tool handlers reach through the
    request context; whoever opened the context closes it after the server stops.
    Every call is checked against the caller's role, every write against its write
    token, and every write and refused call goes to the audit log.
    """

    def __init__(
        self, app_context: AppContext, default_role: AgentRole | None = None
    ) -> None:
        """
        :param app_context: Open context whose services the tools call
        :param default_role: Role of a connection that names none: the one stdio
            client, or an HTTP client without the role header; None allows only
            `check_health`
        """
        self._app_context = app_context
        self._default_role = default_role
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
        at once, each naming its role in the `X-Debate-Role` header.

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
        Register a tool handler behind the access checks, turning whatever it raises
        into a tool error the agent can read: an `AppException` keeps its code,
        anything else becomes INTERNAL_ERROR, logged with its traceback.

        :param tool_handler: Module-level handler; its signature and docstring
            become the tool's input schema and description
        """
        tool_name = tool_handler.__name__

        @functools.wraps(tool_handler)
        async def handle_tool_call(*args: Any, **kwargs: Any) -> Any:
            try:
                return await self._call_checked(tool_name, tool_handler, args, kwargs)
            except AppException as app_exception:
                raise ToolError(
                    self._build_tool_error_message(
                        app_exception.error_code, app_exception.details
                    )
                ) from app_exception
            except Exception as error:
                logger.exception("Tool {} failed unexpectedly", tool_name)
                raise ToolError(
                    self._build_tool_error_message(AppErrorCode.INTERNAL_ERROR, None)
                ) from error

        self._mcp_server.add_tool(
            handle_tool_call, description=inspect.getdoc(tool_handler)
        )

    async def _call_checked(
        self,
        tool_name: str,
        tool_handler: Callable[..., Awaitable[Any]],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        """
        Check the caller's role and, for a write, its token; run the tool; and
        audit the call when it is a write or was refused.
        """
        access_policy = self._app_context.build_access_policy()
        is_write = access_policy.is_write_tool(tool_name)
        role: AgentRole | None = None
        scope = access_policy.write_scope(tool_name, kwargs) if is_write else None
        try:
            role = self._resolve_role(kwargs.get("context"))
            access_policy.check_tool_call(role, tool_name)
            if scope is not None:
                self._app_context.build_write_token_service().verify(
                    kwargs.get("write_token"), tool_name, scope
                )
            result = await tool_handler(*args, **kwargs)
        except AppException as app_exception:
            if is_write or app_exception.error_code in POLICY_ERROR_CODES:
                outcome = (
                    AuditOutcome.REFUSED
                    if app_exception.error_code in POLICY_ERROR_CODES
                    else AuditOutcome.FAILED
                )
                await self._audit_quietly(
                    role, tool_name, scope, outcome, app_exception.error_code, kwargs
                )
            raise
        if is_write:
            # Not quiet: a write that can't be audited is reported as failed, and
            # its retry, with the same idempotency key, writes nothing twice.
            await self._app_context.build_audit_log_service().record(
                role,
                tool_name,
                scope,
                AuditOutcome.ALLOWED,
                None,
                self._audited_arguments(kwargs),
            )
        return result

    def _resolve_role(self, context: Any) -> AgentRole | None:
        """
        The caller's role: the HTTP role header when there is one, otherwise the
        server's default role.

        :raises AppException: ROLE_UNKNOWN when the header names no known role
        """
        # Only an HTTP request carries headers; stdio and in-memory calls have none.
        request_context = getattr(context, "request_context", None)
        request = getattr(request_context, "request", None)
        headers: Mapping[str, str] | None = getattr(request, "headers", None)
        role_header = headers.get(MCP_ROLE_HEADER) if headers is not None else None
        if role_header is None:
            return self._default_role
        try:
            return AgentRole(role_header.strip().lower())
        except ValueError as error:
            raise AppException(
                AppErrorCode.ROLE_UNKNOWN, details=[{"role": role_header}]
            ) from error

    async def _audit_quietly(
        self,
        role: AgentRole | None,
        tool_name: str,
        scope: tuple[str, ...] | None,
        outcome: AuditOutcome,
        error_code: AppErrorCode,
        kwargs: dict[str, Any],
    ) -> None:
        """Audit a failed call; a failure here is logged, not raised, so the
        caller still gets the call's own error."""
        try:
            await self._app_context.build_audit_log_service().record(
                role,
                tool_name,
                scope,
                outcome,
                error_code.name,
                self._audited_arguments(kwargs),
            )
        except Exception:
            logger.exception("Auditing a call to {} failed", tool_name)

    @staticmethod
    def _audited_arguments(kwargs: Mapping[str, Any]) -> dict[str, Any]:
        """The call's arguments without the SDK context."""
        return {name: value for name, value in kwargs.items() if name != "context"}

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

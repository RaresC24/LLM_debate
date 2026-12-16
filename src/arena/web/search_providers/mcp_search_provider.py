import asyncio
import re
from abc import abstractmethod
from contextlib import AsyncExitStack
from typing import Any

import httpx2
from mcp import Client, StdioServerParameters
from mcp.client import Transport
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult, TextContent
from pydantic import SecretStr

from arena.config.logging import get_logger
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.web.models.search import SearchProviderName, SearchResultModel
from arena.web.search_providers.search_provider import SearchProvider

logger = get_logger(__name__)

# One search: connecting, the handshake and the tool call together.
MCP_SEARCH_TIMEOUT_SECONDS = 60.0

# What `Client` connects to: a hosted server's transport or a local process.
McpServerTarget = Transport | StdioServerParameters


class McpSearchProvider(SearchProvider):
    """
    A search engine reached through the search tool of its MCP server.

    Each search opens its own connection and closes it, so nothing outlives the
    call. A subclass says how to reach the server, how to call its tool and how to
    read the answer. Stateless apart from the API key; created once at startup.
    """

    def __init__(self, api_key: SecretStr) -> None:
        """
        :param api_key: Key the provider's MCP server is called with
        """
        self._api_key = api_key

    @property
    @abstractmethod
    def provider_name(self) -> SearchProviderName:
        """Name of the provider, in results and error details."""

    async def find_search_results(
        self, query: str, result_count: int
    ) -> list[SearchResultModel]:
        """
        Search through the provider's MCP search tool.

        :param query: What to search for
        :param result_count: The most results to return
        :return: The results, best first, ranked from 1; empty when nothing matches
        :raises AppException: SEARCH_PROVIDER_REQUEST_FAILED when the server can't be
            reached, its tool reports an error or its answer can't be read
        """
        call_tool_result = await self._call_search_tool(query, result_count)
        tool_texts = [
            content.text
            for content in call_tool_result.content
            if isinstance(content, TextContent)
        ]
        if call_tool_result.is_error:
            if self._is_no_results_error(tool_texts):
                return []
            logger.error(
                "The {} search tool answered with an error", self.provider_name
            )
            raise self._build_request_failed_exception()
        return self._build_search_results(tool_texts)[:result_count]

    async def _call_search_tool(self, query: str, result_count: int) -> CallToolResult:
        """Connect to the server, call its search tool and disconnect."""
        try:
            async with (
                asyncio.timeout(MCP_SEARCH_TIMEOUT_SECONDS),
                AsyncExitStack() as exit_stack,
            ):
                mcp_server_target = await self._open_mcp_server_target(exit_stack)
                mcp_client = await exit_stack.enter_async_context(
                    Client(mcp_server_target)
                )
                return await mcp_client.call_tool(
                    self._get_search_tool_name(),
                    self._build_tool_arguments(query, result_count),
                )
        # The MCP SDK raises transport, protocol, process and task-group errors of
        # many types, wrapped in exception groups, so no narrower type covers them.
        except Exception as error:
            logger.exception("Searching {} failed", self.provider_name)
            raise self._build_request_failed_exception() from error

    @abstractmethod
    async def _open_mcp_server_target(
        self, exit_stack: AsyncExitStack
    ) -> McpServerTarget:
        """Return what `Client` connects to; resources it opens go on the stack."""

    @abstractmethod
    def _get_search_tool_name(self) -> str:
        """Return the name of the server's web search tool."""

    @abstractmethod
    def _build_tool_arguments(self, query: str, result_count: int) -> dict[str, Any]:
        """Build the search tool's arguments, within the tool's own limits."""

    @abstractmethod
    def _build_search_results(self, tool_texts: list[str]) -> list[SearchResultModel]:
        """Read the search results out of the tool's text answer."""

    def _is_no_results_error(self, tool_texts: list[str]) -> bool:
        """
        Return whether an error answer only says nothing matched.

        By default every error answer is a failure; a server that reports an empty
        search as an error overrides this.
        """
        return False

    def _raise_when_answer_unreadable(
        self, answer_text: str, search_results: list[SearchResultModel]
    ) -> None:
        """
        Raise when an answer has text but no result could be read from it.

        Returning nothing instead would be cached and replayed as "nothing found",
        hiding a change in the server's answer format.

        :raises AppException: SEARCH_PROVIDER_REQUEST_FAILED when that happens
        """
        if answer_text.strip() and not search_results:
            logger.error(
                "No result could be read from the {} answer", self.provider_name
            )
            raise self._build_request_failed_exception()

    async def _open_http_mcp_server_target(
        self, exit_stack: AsyncExitStack, server_url: str, headers: dict[str, str]
    ) -> McpServerTarget:
        """
        Reach a hosted MCP server over streamable HTTP, sending the key in a header.

        The key goes in a header, not the URL, so it never shows in a logged URL.
        """
        mcp_http_client = await exit_stack.enter_async_context(
            httpx2.AsyncClient(
                headers=headers, timeout=httpx2.Timeout(MCP_SEARCH_TIMEOUT_SECONDS)
            )
        )
        return streamable_http_client(server_url, http_client=mcp_http_client)

    def _build_search_result(
        self, title: str, source_url: str, snippet: str, rank: int
    ) -> SearchResultModel:
        """Build one result of this provider."""
        return SearchResultModel(
            title=title,
            source_url=source_url,
            snippet=snippet,
            provider_name=self.provider_name,
            rank=rank,
        )

    @staticmethod
    def _build_labelled_fields(
        record_text: str, field_pattern: re.Pattern[str]
    ) -> dict[str, str]:
        """
        Read the `Label: value` lines of one result written as text.

        A value runs to the next line that starts with a known label, so a value
        may span lines; text before the first label is ignored.
        """
        record_parts = field_pattern.split(record_text)
        return {
            label: value.strip()
            for label, value in zip(record_parts[1::2], record_parts[2::2], strict=True)
        }

    def _build_request_failed_exception(self) -> AppException:
        """Build the error for a search this provider couldn't answer."""
        return AppException(
            AppErrorCode.SEARCH_PROVIDER_REQUEST_FAILED,
            details=[{"provider_name": self.provider_name.value}],
        )

from contextlib import AsyncExitStack
from unittest.mock import AsyncMock, patch

import pytest
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult
from pydantic import SecretStr

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.web.search_providers.exa_search_provider import (
    EXA_MCP_SERVER_URL,
    ExaSearchProvider,
)
from tests.unit.web.search_providers.fake_mcp_search_provider import (
    build_tool_answer,
)

MCP_SEARCH_PROVIDER_MODULE = "arena.web.search_providers.mcp_search_provider"
EXA_ANSWER = """Title: Nuclear power in France
URL: https://news.test/nuclear
Published: 2024-03-05T00:00:00.000Z
Author: N/A
Highlights:
France gets 70% of its power.
Reactors are ageing.

---

Title: N/A
URL: https://untitled.test/page
Published: N/A
Author: N/A
Text: Untitled page text."""


def build_fake_exa_server(
    tool_answer: CallToolResult, received_arguments: list[tuple[str, int]]
) -> MCPServer:
    fake_exa_server = MCPServer("fake-exa")

    @fake_exa_server.tool(name="web_search_exa")
    async def web_search_exa(query: str, numResults: int) -> CallToolResult:  # noqa: N803 -- Exa's argument name
        received_arguments.append((query, numResults))
        return tool_answer

    return fake_exa_server


async def find_exa_results(
    fake_exa_server: MCPServer, result_count: int
) -> list[tuple[str, str, str, int]]:
    with patch.object(
        ExaSearchProvider,
        "_open_mcp_server_target",
        AsyncMock(return_value=fake_exa_server),
    ):
        search_results = await ExaSearchProvider(
            SecretStr("fake-key")
        ).find_search_results("nuclear power", result_count)
    return [
        (result.title, result.source_url, result.snippet, result.rank)
        for result in search_results
    ]


class TestExaSearchProvider:
    @pytest.mark.asyncio
    async def test_find_search_results_reads_the_labelled_blocks(self) -> None:
        received_arguments: list[tuple[str, int]] = []
        fake_exa_server = build_fake_exa_server(
            build_tool_answer(EXA_ANSWER), received_arguments
        )

        search_results = await find_exa_results(fake_exa_server, 5)

        assert received_arguments == [("nuclear power", 5)]
        assert search_results == [
            (
                "Nuclear power in France",
                "https://news.test/nuclear",
                "France gets 70% of its power.\nReactors are ageing.",
                1,
            ),
            ("", "https://untitled.test/page", "Untitled page text.", 2),
        ]

    @pytest.mark.asyncio
    async def test_find_search_results_reads_the_no_results_answer(self) -> None:
        fake_exa_server = build_fake_exa_server(
            build_tool_answer("No search results found. Please try a different query."),
            [],
        )

        assert await find_exa_results(fake_exa_server, 5) == []

    @pytest.mark.asyncio
    async def test_open_mcp_server_sends_the_key_in_the_api_key_header(self) -> None:
        with (
            patch(f"{MCP_SEARCH_PROVIDER_MODULE}.httpx2") as httpx2_mock,
            patch(
                f"{MCP_SEARCH_PROVIDER_MODULE}.streamable_http_client"
            ) as streamable_http_client_mock,
        ):
            async with AsyncExitStack() as exit_stack:
                await ExaSearchProvider(SecretStr("fake-key"))._open_mcp_server_target(
                    exit_stack
                )

        assert httpx2_mock.AsyncClient.call_args.kwargs["headers"] == {
            "x-api-key": "fake-key"
        }
        assert streamable_http_client_mock.call_args.args == (EXA_MCP_SERVER_URL,)

    @pytest.mark.asyncio
    async def test_find_search_results_raises_when_no_result_can_be_read(
        self,
    ) -> None:
        fake_exa_server = build_fake_exa_server(
            build_tool_answer("Title: Moved link\nLink: https://news.test/nuclear"), []
        )

        with pytest.raises(AppException) as error:
            await find_exa_results(fake_exa_server, 5)

        assert error.value.error_code is AppErrorCode.SEARCH_PROVIDER_REQUEST_FAILED

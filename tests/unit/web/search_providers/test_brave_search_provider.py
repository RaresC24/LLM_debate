import json
from contextlib import AsyncExitStack
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from mcp import StdioServerParameters
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult
from pydantic import SecretStr

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.web.search_providers.brave_search_provider import BraveSearchProvider
from tests.unit.web.search_providers.fake_mcp_search_provider import (
    build_tool_answer,
)


def build_brave_web_result(url: str, title: str, description: str) -> str:
    return json.dumps(
        {"url": url, "title": title, "description": description, "extra_snippets": []}
    )


def build_fake_brave_server(
    tool_answer: CallToolResult, received_arguments: list[dict[str, Any]]
) -> MCPServer:
    fake_brave_server = MCPServer("fake-brave")

    @fake_brave_server.tool(name="brave_web_search")
    async def brave_web_search(
        query: str, count: int, result_filter: list[str], text_decorations: bool
    ) -> CallToolResult:
        received_arguments.append(
            {
                "query": query,
                "count": count,
                "result_filter": result_filter,
                "text_decorations": text_decorations,
            }
        )
        return tool_answer

    return fake_brave_server


async def find_brave_results(
    fake_brave_server: MCPServer, result_count: int = 5
) -> list[tuple[str, str, str, int]]:
    with patch.object(
        BraveSearchProvider,
        "_open_mcp_server_target",
        AsyncMock(return_value=fake_brave_server),
    ):
        search_results = await BraveSearchProvider(
            SecretStr("fake-key")
        ).find_search_results("nuclear power", result_count)
    return [
        (result.title, result.source_url, result.snippet, result.rank)
        for result in search_results
    ]


class TestBraveSearchProvider:
    @pytest.mark.asyncio
    async def test_find_search_results_reads_one_json_result_per_item(self) -> None:
        received_arguments: list[dict[str, Any]] = []
        fake_brave_server = build_fake_brave_server(
            build_tool_answer(
                build_brave_web_result(
                    "https://news.test/nuclear", "Nuclear power", "France gets 70%."
                ),
                build_brave_web_result("https://b.test/2", "Second", "More text."),
            ),
            received_arguments,
        )

        search_results = await find_brave_results(fake_brave_server, 30)

        assert received_arguments == [
            {
                "query": "nuclear power",
                "count": 20,
                "result_filter": ["web"],
                "text_decorations": False,
            }
        ]
        assert search_results == [
            ("Nuclear power", "https://news.test/nuclear", "France gets 70%.", 1),
            ("Second", "https://b.test/2", "More text.", 2),
        ]

    @pytest.mark.asyncio
    async def test_find_search_results_reads_the_no_results_error_as_empty(
        self,
    ) -> None:
        fake_brave_server = build_fake_brave_server(
            build_tool_answer("No web results found\n", is_error=True), []
        )

        assert await find_brave_results(fake_brave_server) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tool_answer",
        [
            build_tool_answer("Rate limit exceeded", is_error=True),
            build_tool_answer("Summarizer key: abc"),
            build_tool_answer(json.dumps({"title": "No URL"})),
        ],
    )
    async def test_find_search_results_raises_on_an_error_or_unreadable_answer(
        self, tool_answer: CallToolResult
    ) -> None:
        fake_brave_server = build_fake_brave_server(tool_answer, [])

        with pytest.raises(AppException) as error:
            await find_brave_results(fake_brave_server)

        assert error.value.error_code is AppErrorCode.SEARCH_PROVIDER_REQUEST_FAILED
        assert error.value.details == [{"provider_name": "brave"}]

    @pytest.mark.asyncio
    async def test_open_mcp_server_starts_the_pinned_server_with_the_key(
        self,
    ) -> None:
        async with AsyncExitStack() as exit_stack:
            mcp_server = await BraveSearchProvider(
                SecretStr("fake-key")
            )._open_mcp_server_target(exit_stack)

        assert isinstance(mcp_server, StdioServerParameters)
        assert mcp_server.command == "npx"
        assert mcp_server.args == [
            "-y",
            "@brave/brave-search-mcp-server@2.2.0",
            "--transport",
            "stdio",
        ]
        assert mcp_server.env == {"BRAVE_API_KEY": "fake-key"}

    @pytest.mark.asyncio
    async def test_find_search_results_reads_a_result_without_title_or_text(
        self,
    ) -> None:
        fake_brave_server = build_fake_brave_server(
            build_tool_answer(
                json.dumps(
                    {
                        "url": "https://news.test/nuclear",
                        "title": None,
                        "description": None,
                    }
                )
            ),
            [],
        )

        assert await find_brave_results(fake_brave_server) == [
            ("", "https://news.test/nuclear", "", 1)
        ]

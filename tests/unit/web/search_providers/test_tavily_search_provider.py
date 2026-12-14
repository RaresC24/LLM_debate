import json
from contextlib import AsyncExitStack
from unittest.mock import AsyncMock, patch

import pytest
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult
from pydantic import SecretStr

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.web.models.search import SearchProviderName
from arena.web.search_providers.tavily_search_provider import (
    TAVILY_MCP_SERVER_URL,
    TavilySearchProvider,
)
from tests.unit.web.search_providers.fake_mcp_search_provider import (
    build_tool_answer,
)

MCP_SEARCH_PROVIDER_MODULE = "arena.web.search_providers.mcp_search_provider"
TAVILY_ANSWER = json.dumps(
    {
        "query": "nuclear power",
        "answer": None,
        "images": [],
        "results": [
            {
                "url": "https://news.test/nuclear",
                "title": "Nuclear power in France",
                "score": 0.8,
                "content": "France gets 70% of its power\nfrom nuclear plants.",
                "raw_content": None,
                "id": "7a1c-00",
            },
            {
                "url": "https://untitled.test/page",
                "title": None,
                "score": 0.5,
                "content": "Untitled page text.",
                "raw_content": None,
                "id": "7a1c-01",
            },
        ],
        "request_id": "7a1c",
    }
)


def build_fake_tavily_server(
    tool_answer: CallToolResult, received_arguments: list[tuple[str, int]]
) -> MCPServer:
    fake_tavily_server = MCPServer("fake-tavily")

    @fake_tavily_server.tool(name="tavily_search")
    async def tavily_search(query: str, max_results: int) -> CallToolResult:
        received_arguments.append((query, max_results))
        return tool_answer

    return fake_tavily_server


async def find_tavily_results(
    fake_tavily_server: MCPServer, result_count: int
) -> list[tuple[str, str, str, int]]:
    with patch.object(
        TavilySearchProvider,
        "_open_mcp_server_target",
        AsyncMock(return_value=fake_tavily_server),
    ):
        search_results = await TavilySearchProvider(
            SecretStr("fake-key")
        ).find_search_results("nuclear power", result_count)
    assert {result.provider_name for result in search_results} <= {
        SearchProviderName.TAVILY
    }
    return [
        (result.title, result.source_url, result.snippet, result.rank)
        for result in search_results
    ]


class TestTavilySearchProvider:
    @pytest.mark.asyncio
    async def test_find_search_results_reads_the_json_results(self) -> None:
        fake_tavily_server = build_fake_tavily_server(
            build_tool_answer(TAVILY_ANSWER), []
        )

        search_results = await find_tavily_results(fake_tavily_server, 5)

        assert search_results == [
            (
                "Nuclear power in France",
                "https://news.test/nuclear",
                "France gets 70% of its power\nfrom nuclear plants.",
                1,
            ),
            ("", "https://untitled.test/page", "Untitled page text.", 2),
        ]

    @pytest.mark.asyncio
    async def test_find_search_results_reads_an_answer_without_results(self) -> None:
        fake_tavily_server = build_fake_tavily_server(
            build_tool_answer(json.dumps({"query": "nuclear power", "results": []})),
            [],
        )

        assert await find_tavily_results(fake_tavily_server, 5) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("result_count", "max_results", "kept_count"),
        [(1, 5, 1), (7, 7, 2), (30, 20, 2)],
    )
    async def test_find_search_results_asks_within_the_tool_limits(
        self, result_count: int, max_results: int, kept_count: int
    ) -> None:
        received_arguments: list[tuple[str, int]] = []
        fake_tavily_server = build_fake_tavily_server(
            build_tool_answer(TAVILY_ANSWER), received_arguments
        )

        search_results = await find_tavily_results(fake_tavily_server, result_count)

        assert received_arguments == [("nuclear power", max_results)]
        assert len(search_results) == kept_count

    @pytest.mark.asyncio
    async def test_open_mcp_server_sends_the_key_as_a_bearer_header(self) -> None:
        with (
            patch(f"{MCP_SEARCH_PROVIDER_MODULE}.httpx2") as httpx2_mock,
            patch(
                f"{MCP_SEARCH_PROVIDER_MODULE}.streamable_http_client"
            ) as streamable_http_client_mock,
        ):
            async with AsyncExitStack() as exit_stack:
                mcp_server = await TavilySearchProvider(
                    SecretStr("fake-key")
                )._open_mcp_server_target(exit_stack)

        assert httpx2_mock.AsyncClient.call_args.kwargs["headers"] == {
            "Authorization": "Bearer fake-key"
        }
        mcp_http_client = httpx2_mock.AsyncClient.return_value.__aenter__.return_value
        streamable_http_client_mock.assert_called_once_with(
            TAVILY_MCP_SERVER_URL, http_client=mcp_http_client
        )
        assert mcp_server is streamable_http_client_mock.return_value
        httpx2_mock.AsyncClient.return_value.__aexit__.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tool_text",
        [
            "Detailed Results:\n\nTitle: Old format\nURL: https://news.test/nuclear",
            json.dumps({"query": "nuclear power"}),
            json.dumps({"results": [{"title": "No link", "content": "Text"}]}),
        ],
    )
    async def test_find_search_results_raises_when_no_result_can_be_read(
        self, tool_text: str
    ) -> None:
        fake_tavily_server = build_fake_tavily_server(build_tool_answer(tool_text), [])

        with pytest.raises(AppException) as error:
            await find_tavily_results(fake_tavily_server, 5)

        assert error.value.error_code is AppErrorCode.SEARCH_PROVIDER_REQUEST_FAILED
        assert error.value.details == [{"provider_name": "tavily"}]

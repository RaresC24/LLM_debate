from collections.abc import Callable, Iterator
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from arena.config.settings import HttpClientSettings
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.http_client import HttpClient
from arena.web.models.search import SearchProviderName, SearchResultModel
from arena.web.search_providers.wikipedia_search_provider import (
    WikipediaSearchProvider,
)

SLEEP_PATH = "arena.helper.http_client.asyncio.sleep"
LOGGER_PATH = "arena.web.search_providers.wikipedia_search_provider.logger"
QUERY = "nuclear power in France"


def build_search_answer(search_hits: list[dict[str, Any]]) -> dict[str, Any]:
    return {"batchcomplete": True, "query": {"search": search_hits}}


def build_wikipedia_search_provider(
    handler: Callable[[httpx.Request], httpx.Response],
) -> WikipediaSearchProvider:
    http_client = HttpClient(
        HttpClientSettings(), transport=httpx.MockTransport(handler)
    )
    return WikipediaSearchProvider(http_client)


class TestWikipediaSearchProvider:
    @pytest.fixture(autouse=True)
    def sleep_mock(self) -> Iterator[AsyncMock]:
        with patch(SLEEP_PATH, new=AsyncMock()) as sleep_mock:
            yield sleep_mock

    @pytest.mark.asyncio
    async def test_find_search_results_returns_articles_with_their_urls(self) -> None:
        sent_requests: list[httpx.Request] = []

        def answer(request: httpx.Request) -> httpx.Response:
            sent_requests.append(request)
            return httpx.Response(
                200,
                json=build_search_answer(
                    [
                        {
                            "title": "Nuclear power in France",
                            "snippet": '<span class="searchmatch">Nuclear</span>'
                            " power &amp; the grid",
                        }
                    ]
                ),
            )

        provider = build_wikipedia_search_provider(answer)

        search_results = await provider.find_search_results(QUERY, 3)

        assert search_results == [
            SearchResultModel(
                title="Nuclear power in France",
                source_url="https://en.wikipedia.org/wiki/Nuclear_power_in_France",
                snippet="Nuclear power & the grid",
                provider_name=SearchProviderName.WIKIPEDIA,
                rank=1,
            )
        ]
        query_params = sent_requests[0].url.params
        assert query_params["srsearch"] == QUERY
        assert query_params["srlimit"] == "3"
        assert query_params["list"] == "search"
        assert "debate-arena" in sent_requests[0].headers["User-Agent"]

    @pytest.mark.asyncio
    async def test_find_search_results_returns_nothing_when_nothing_matches(
        self,
    ) -> None:
        provider = build_wikipedia_search_provider(
            lambda request: httpx.Response(200, json=build_search_answer([]))
        )

        assert await provider.find_search_results(QUERY, 3) == []

    @pytest.mark.asyncio
    async def test_find_search_results_raises_when_wikipedia_fails(self) -> None:
        provider = build_wikipedia_search_provider(
            lambda request: httpx.Response(503, text="Service Unavailable")
        )

        with pytest.raises(AppException) as error:
            await provider.find_search_results(QUERY, 3)

        assert error.value.error_code is AppErrorCode.SEARCH_PROVIDER_REQUEST_FAILED
        assert error.value.details == [{"provider_name": "wikipedia"}]

    @pytest.mark.asyncio
    async def test_find_search_results_logs_a_failed_request_in_one_line(
        self,
    ) -> None:
        provider = build_wikipedia_search_provider(
            lambda request: httpx.Response(503, text="Service Unavailable")
        )

        with patch(LOGGER_PATH) as logger_mock, pytest.raises(AppException):
            await provider.find_search_results(QUERY, 3)

        logger_mock.error.assert_called_once()
        assert logger_mock.error.call_args.args[1:] == ("EXTERNAL_REQUEST_FAILED",)
        logger_mock.exception.assert_not_called()

    @pytest.mark.asyncio
    async def test_find_search_results_raises_when_the_answer_is_unexpected(
        self,
    ) -> None:
        provider = build_wikipedia_search_provider(
            lambda request: httpx.Response(
                200, json={"error": {"code": "badvalue", "info": "Bad value"}}
            )
        )

        with pytest.raises(AppException) as error:
            await provider.find_search_results(QUERY, 3)

        assert error.value.error_code is AppErrorCode.SEARCH_PROVIDER_REQUEST_FAILED

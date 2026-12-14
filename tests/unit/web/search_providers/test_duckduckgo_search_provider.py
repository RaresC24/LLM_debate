from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import pytest
from ddgs.exceptions import DDGSException, RatelimitException

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.web.models.search import SearchProviderName, SearchResultModel
from arena.web.search_providers.duckduckgo_search_provider import (
    DUCKDUCKGO_BACKEND,
    DuckDuckGoSearchProvider,
)

DDGS_PATH = "arena.web.search_providers.duckduckgo_search_provider.DDGS"
QUERY = "france nuclear share of electricity"


class TestDuckDuckGoSearchProvider:
    @pytest.fixture
    def ddgs_mock(self) -> Iterator[MagicMock]:
        with patch(DDGS_PATH) as ddgs_mock:
            yield ddgs_mock

    @pytest.mark.asyncio
    async def test_find_search_results_returns_ranked_results(
        self, ddgs_mock: MagicMock
    ) -> None:
        ddgs_mock.return_value.text.return_value = [
            {"title": "Nuclear in France", "href": "https://a.test/1", "body": "70%"},
            {"title": "Energy mix", "href": "https://b.test/2", "body": "Mix"},
        ]

        search_results = await DuckDuckGoSearchProvider().find_search_results(QUERY, 2)

        assert search_results == [
            SearchResultModel(
                title="Nuclear in France",
                source_url="https://a.test/1",
                snippet="70%",
                provider_name=SearchProviderName.DUCKDUCKGO,
                rank=1,
            ),
            SearchResultModel(
                title="Energy mix",
                source_url="https://b.test/2",
                snippet="Mix",
                provider_name=SearchProviderName.DUCKDUCKGO,
                rank=2,
            ),
        ]
        ddgs_mock.return_value.text.assert_called_once_with(
            QUERY, max_results=2, backend=DUCKDUCKGO_BACKEND
        )

    @pytest.mark.asyncio
    async def test_find_search_results_reads_missing_fields_as_empty(
        self, ddgs_mock: MagicMock
    ) -> None:
        ddgs_mock.return_value.text.return_value = [
            {"title": None, "href": "https://a.test/1"}
        ]

        search_results = await DuckDuckGoSearchProvider().find_search_results(QUERY, 1)

        assert (search_results[0].title, search_results[0].snippet) == ("", "")

    @pytest.mark.asyncio
    async def test_find_search_results_raises_when_nothing_matches(
        self, ddgs_mock: MagicMock
    ) -> None:
        ddgs_mock.return_value.text.side_effect = DDGSException("No results found.")

        with pytest.raises(AppException) as error:
            await DuckDuckGoSearchProvider().find_search_results(QUERY, 5)

        assert error.value.error_code is AppErrorCode.SEARCH_PROVIDER_REQUEST_FAILED
        assert error.value.details == [{"provider_name": "duckduckgo"}]

    @pytest.mark.asyncio
    async def test_find_search_results_raises_when_rate_limited(
        self, ddgs_mock: MagicMock
    ) -> None:
        ddgs_mock.return_value.text.side_effect = RatelimitException("202 Ratelimit")

        with pytest.raises(AppException) as error:
            await DuckDuckGoSearchProvider().find_search_results(QUERY, 5)

        assert error.value.error_code is AppErrorCode.SEARCH_PROVIDER_REQUEST_FAILED
        assert error.value.details == [{"provider_name": "duckduckgo"}]

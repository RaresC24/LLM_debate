from unittest.mock import AsyncMock

import pytest

from arena.config.settings import WebSettings
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.web.models.search import SearchProviderName, SearchResultModel
from arena.web.search_providers.search_provider import SearchProvider
from arena.web.services.search import SearchService

QUERY = "nuclear energy emissions"


def build_search_result(
    source_url: str,
    rank: int = 1,
    provider_name: SearchProviderName = SearchProviderName.DUCKDUCKGO,
    title: str = "Title",
    snippet: str = "Snippet",
) -> SearchResultModel:
    return SearchResultModel(
        title=title,
        source_url=source_url,
        snippet=snippet,
        provider_name=provider_name,
        rank=rank,
    )


def build_search_service(
    duckduckgo_provider_mock: AsyncMock,
    wikipedia_provider_mock: AsyncMock,
    is_fact_check_blocklist_enabled: bool = False,
) -> SearchService:
    web_settings = WebSettings(
        is_fact_check_blocklist_enabled=is_fact_check_blocklist_enabled
    )
    return SearchService(
        web_settings,
        {
            SearchProviderName.DUCKDUCKGO: duckduckgo_provider_mock,
            SearchProviderName.WIKIPEDIA: wikipedia_provider_mock,
        },
    )


class TestSearchService:
    @pytest.fixture
    def duckduckgo_provider_mock(self) -> AsyncMock:
        return AsyncMock(spec=SearchProvider)

    @pytest.fixture
    def wikipedia_provider_mock(self) -> AsyncMock:
        return AsyncMock(spec=SearchProvider)

    @pytest.mark.asyncio
    async def test_find_search_results_asks_the_configured_providers_by_default(
        self, duckduckgo_provider_mock: AsyncMock, wikipedia_provider_mock: AsyncMock
    ) -> None:
        duckduckgo_provider_mock.find_search_results.return_value = [
            build_search_result("https://a.test/1")
        ]
        search_service = build_search_service(
            duckduckgo_provider_mock, wikipedia_provider_mock
        )

        search_results = await search_service.find_search_results(QUERY, 5)

        assert [result.source_url for result in search_results] == ["https://a.test/1"]
        duckduckgo_provider_mock.find_search_results.assert_awaited_once_with(QUERY, 5)
        wikipedia_provider_mock.find_search_results.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_find_search_results_interleaves_providers_by_rank(
        self, duckduckgo_provider_mock: AsyncMock, wikipedia_provider_mock: AsyncMock
    ) -> None:
        duckduckgo_provider_mock.find_search_results.return_value = [
            build_search_result("https://a.test/1", rank=1),
            build_search_result("https://a.test/2", rank=2),
            build_search_result("https://a.test/3", rank=3),
        ]
        wikipedia_provider_mock.find_search_results.return_value = [
            build_search_result(
                "https://wiki.test/1", provider_name=SearchProviderName.WIKIPEDIA
            )
        ]
        search_service = build_search_service(
            duckduckgo_provider_mock, wikipedia_provider_mock
        )

        search_results = await search_service.find_search_results(
            QUERY,
            3,
            [SearchProviderName.DUCKDUCKGO, SearchProviderName.WIKIPEDIA],
        )

        assert [(result.source_url, result.rank) for result in search_results] == [
            ("https://a.test/1", 1),
            ("https://wiki.test/1", 2),
            ("https://a.test/2", 3),
        ]

    @pytest.mark.asyncio
    async def test_find_search_results_drops_duplicates_and_non_web_urls(
        self, duckduckgo_provider_mock: AsyncMock, wikipedia_provider_mock: AsyncMock
    ) -> None:
        duckduckgo_provider_mock.find_search_results.return_value = [
            build_search_result("https://a.test/page?utm_source=x", rank=1),
            build_search_result("https://www.a.test/page/", rank=2),
            build_search_result("", rank=3),
            build_search_result("mailto:someone@a.test", rank=4),
            build_search_result(" https://b.test/page ", title=" Kept ", rank=5),
        ]
        search_service = build_search_service(
            duckduckgo_provider_mock, wikipedia_provider_mock
        )

        search_results = await search_service.find_search_results(QUERY, 10)

        assert search_results == [
            build_search_result("https://a.test/page?utm_source=x", rank=1),
            build_search_result("https://b.test/page", title="Kept", rank=2),
        ]

    @pytest.mark.asyncio
    async def test_find_search_results_hides_fact_check_sites_when_blocked(
        self, duckduckgo_provider_mock: AsyncMock, wikipedia_provider_mock: AsyncMock
    ) -> None:
        duckduckgo_provider_mock.find_search_results.return_value = [
            build_search_result("https://www.politifact.com/factchecks/claim/"),
            build_search_result("https://a.test/1", rank=2),
        ]
        search_service = build_search_service(
            duckduckgo_provider_mock,
            wikipedia_provider_mock,
            is_fact_check_blocklist_enabled=True,
        )

        search_results = await search_service.find_search_results(QUERY, 5)

        assert [result.source_url for result in search_results] == ["https://a.test/1"]

    @pytest.mark.asyncio
    async def test_find_search_results_keeps_fact_check_sites_by_default(
        self, duckduckgo_provider_mock: AsyncMock, wikipedia_provider_mock: AsyncMock
    ) -> None:
        duckduckgo_provider_mock.find_search_results.return_value = [
            build_search_result("https://www.politifact.com/factchecks/claim/")
        ]
        search_service = build_search_service(
            duckduckgo_provider_mock, wikipedia_provider_mock
        )

        search_results = await search_service.find_search_results(QUERY, 5)

        assert len(search_results) == 1

    @pytest.mark.asyncio
    async def test_find_search_results_raises_when_a_provider_fails(
        self, duckduckgo_provider_mock: AsyncMock, wikipedia_provider_mock: AsyncMock
    ) -> None:
        duckduckgo_provider_mock.find_search_results.side_effect = AppException(
            AppErrorCode.SEARCH_PROVIDER_REQUEST_FAILED
        )
        search_service = build_search_service(
            duckduckgo_provider_mock, wikipedia_provider_mock
        )

        with pytest.raises(AppException) as error:
            await search_service.find_search_results(QUERY, 5)

        assert error.value.error_code is AppErrorCode.SEARCH_PROVIDER_REQUEST_FAILED

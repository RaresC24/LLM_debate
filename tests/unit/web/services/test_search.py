from collections.abc import Iterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from arena.config.settings import WebSettings
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.web.mapper.web_search_mapper import WebSearchMapper
from arena.web.models.search import SearchProviderName
from arena.web.search_providers.search_provider import SearchProvider
from arena.web.services.search import SearchService
from tests.unit.database.fake_database import build_database_mock
from tests.unit.web.web_builders import build_search_result

WEB_SEARCH_REPOSITORY_PATH = "arena.web.services.search.WebSearchRepository"
LOGGER_PATH = "arena.web.services.search.logger"
FIND_CACHED_SEARCH = "find_by_provider_name_and_query_and_result_count"
QUERY = "nuclear energy emissions"
BOTH_PROVIDERS = [SearchProviderName.DUCKDUCKGO, SearchProviderName.WIKIPEDIA]


def build_search_service(
    duckduckgo_provider_mock: AsyncMock,
    wikipedia_provider_mock: AsyncMock,
    is_fact_check_blocklist_enabled: bool = False,
    is_frozen: bool = False,
) -> SearchService:
    web_settings = WebSettings(
        is_fact_check_blocklist_enabled=is_fact_check_blocklist_enabled,
        is_frozen=is_frozen,
    )
    return SearchService(
        web_settings,
        {
            SearchProviderName.DUCKDUCKGO: duckduckgo_provider_mock,
            SearchProviderName.WIKIPEDIA: wikipedia_provider_mock,
        },
        build_database_mock(),
        WebSearchMapper(),
    )


class TestSearchService:
    @pytest.fixture(autouse=True)
    def web_search_repository_mock(self) -> Iterator[MagicMock]:
        with patch(WEB_SEARCH_REPOSITORY_PATH, autospec=True) as repository_class_mock:
            repository_mock = repository_class_mock.return_value
            getattr(repository_mock, FIND_CACHED_SEARCH).return_value = None
            yield repository_mock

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
    async def test_find_search_results_raises_the_first_error_when_every_provider_fails(
        self, duckduckgo_provider_mock: AsyncMock, wikipedia_provider_mock: AsyncMock
    ) -> None:
        for provider_name, provider_mock in (
            (SearchProviderName.DUCKDUCKGO, duckduckgo_provider_mock),
            (SearchProviderName.WIKIPEDIA, wikipedia_provider_mock),
        ):
            provider_mock.find_search_results.side_effect = AppException(
                AppErrorCode.SEARCH_PROVIDER_REQUEST_FAILED,
                details=[{"provider_name": provider_name.value}],
            )
        search_service = build_search_service(
            duckduckgo_provider_mock, wikipedia_provider_mock
        )

        with pytest.raises(AppException) as error:
            await search_service.find_search_results(QUERY, 5, BOTH_PROVIDERS)

        assert error.value.error_code is AppErrorCode.SEARCH_PROVIDER_REQUEST_FAILED
        assert error.value.details == [{"provider_name": "duckduckgo"}]
        wikipedia_provider_mock.find_search_results.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_find_search_results_skips_and_logs_a_failing_provider(
        self,
        duckduckgo_provider_mock: AsyncMock,
        wikipedia_provider_mock: AsyncMock,
        web_search_repository_mock: MagicMock,
    ) -> None:
        duckduckgo_provider_mock.find_search_results.side_effect = AppException(
            AppErrorCode.SEARCH_PROVIDER_REQUEST_FAILED
        )
        wikipedia_provider_mock.find_search_results.return_value = [
            build_search_result("https://wiki.test/1")
        ]
        search_service = build_search_service(
            duckduckgo_provider_mock, wikipedia_provider_mock
        )

        with patch(LOGGER_PATH) as logger_mock:
            search_results = await search_service.find_search_results(
                QUERY, 5, BOTH_PROVIDERS
            )

        assert [result.source_url for result in search_results] == [
            "https://wiki.test/1"
        ]
        (saved_search,) = web_search_repository_mock.save.await_args.args
        assert saved_search.provider_name == "wikipedia"
        skip_lines = [call.args[1:] for call in logger_mock.warning.call_args_list]
        assert ("duckduckgo", "SEARCH_PROVIDER_REQUEST_FAILED") in skip_lines
        logger_mock.exception.assert_not_called()

    @pytest.mark.asyncio
    async def test_find_search_results_raises_other_errors_at_once(
        self, duckduckgo_provider_mock: AsyncMock, wikipedia_provider_mock: AsyncMock
    ) -> None:
        duckduckgo_provider_mock.find_search_results.side_effect = AppException(
            AppErrorCode.DATABASE_QUERY_FAILED
        )
        search_service = build_search_service(
            duckduckgo_provider_mock, wikipedia_provider_mock
        )

        with pytest.raises(AppException) as error:
            await search_service.find_search_results(QUERY, 5, BOTH_PROVIDERS)

        assert error.value.error_code is AppErrorCode.DATABASE_QUERY_FAILED
        wikipedia_provider_mock.find_search_results.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_find_search_results_caches_each_provider_answer(
        self,
        duckduckgo_provider_mock: AsyncMock,
        wikipedia_provider_mock: AsyncMock,
        web_search_repository_mock: MagicMock,
    ) -> None:
        duckduckgo_provider_mock.find_search_results.return_value = [
            build_search_result("https://a.test/1")
        ]
        search_service = build_search_service(
            duckduckgo_provider_mock, wikipedia_provider_mock
        )

        await search_service.find_search_results(QUERY, 5)

        web_search_repository_mock.find_by_provider_name_and_query_and_result_count.assert_awaited_once_with(
            "duckduckgo", QUERY, 5
        )
        (saved_search,) = web_search_repository_mock.save.await_args.args
        assert saved_search.provider_name == "duckduckgo"
        assert saved_search.query == QUERY
        assert saved_search.result_count == 5
        assert saved_search.search_results[0]["source_url"] == "https://a.test/1"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_frozen", [False, True])
    async def test_find_search_results_answers_from_the_web_cache(
        self,
        duckduckgo_provider_mock: AsyncMock,
        wikipedia_provider_mock: AsyncMock,
        web_search_repository_mock: MagicMock,
        is_frozen: bool,
    ) -> None:
        cached_results = [build_search_result("https://cached.test/1")]
        find_cached_search = (
            web_search_repository_mock.find_by_provider_name_and_query_and_result_count
        )
        find_cached_search.return_value = WebSearchMapper().build_web_search(
            SearchProviderName.DUCKDUCKGO, QUERY, 5, cached_results
        )
        search_service = build_search_service(
            duckduckgo_provider_mock, wikipedia_provider_mock, is_frozen=is_frozen
        )

        search_results = await search_service.find_search_results(QUERY, 5)

        assert search_results == cached_results
        duckduckgo_provider_mock.find_search_results.assert_not_awaited()
        web_search_repository_mock.save.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_find_search_results_raises_when_frozen_and_not_cached(
        self,
        duckduckgo_provider_mock: AsyncMock,
        wikipedia_provider_mock: AsyncMock,
    ) -> None:
        search_service = build_search_service(
            duckduckgo_provider_mock, wikipedia_provider_mock, is_frozen=True
        )

        with pytest.raises(AppException) as error:
            await search_service.find_search_results(QUERY, 5)

        assert error.value.error_code is AppErrorCode.WEB_CACHE_MISS_IN_FROZEN_MODE
        assert error.value.details == [{"provider_name": "duckduckgo"}]
        duckduckgo_provider_mock.find_search_results.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_find_search_results_skips_an_uncached_provider_when_frozen(
        self,
        duckduckgo_provider_mock: AsyncMock,
        wikipedia_provider_mock: AsyncMock,
        web_search_repository_mock: MagicMock,
    ) -> None:
        cached_results = [build_search_result("https://wiki.test/1")]
        cached_search = WebSearchMapper().build_web_search(
            SearchProviderName.WIKIPEDIA, QUERY, 5, cached_results
        )
        getattr(web_search_repository_mock, FIND_CACHED_SEARCH).side_effect = (
            lambda provider_name, *_: (
                cached_search if provider_name == "wikipedia" else None
            )
        )
        search_service = build_search_service(
            duckduckgo_provider_mock, wikipedia_provider_mock, is_frozen=True
        )

        search_results = await search_service.find_search_results(
            QUERY, 5, BOTH_PROVIDERS
        )

        assert search_results == cached_results
        duckduckgo_provider_mock.find_search_results.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_find_search_results_hides_cached_fact_check_sites_when_blocked(
        self,
        duckduckgo_provider_mock: AsyncMock,
        wikipedia_provider_mock: AsyncMock,
        web_search_repository_mock: MagicMock,
    ) -> None:
        getattr(
            web_search_repository_mock, FIND_CACHED_SEARCH
        ).return_value = WebSearchMapper().build_web_search(
            SearchProviderName.DUCKDUCKGO,
            QUERY,
            5,
            [
                build_search_result("https://www.snopes.com/fact-check/x", rank=1),
                build_search_result("https://news.test/article", rank=2),
            ],
        )
        search_service = build_search_service(
            duckduckgo_provider_mock,
            wikipedia_provider_mock,
            is_fact_check_blocklist_enabled=True,
        )

        search_results = await search_service.find_search_results(QUERY, 5)

        assert [result.source_url for result in search_results] == [
            "https://news.test/article"
        ]

    @pytest.mark.asyncio
    async def test_find_search_results_raises_when_a_provider_has_no_api_key(
        self, duckduckgo_provider_mock: AsyncMock, wikipedia_provider_mock: AsyncMock
    ) -> None:
        search_service = build_search_service(
            duckduckgo_provider_mock, wikipedia_provider_mock
        )

        with pytest.raises(AppException) as error:
            await search_service.find_search_results(
                QUERY, 5, [SearchProviderName.TAVILY]
            )

        assert error.value.error_code is AppErrorCode.SEARCH_PROVIDER_NOT_CONFIGURED
        assert error.value.details == [{"provider_name": "tavily"}]

    @pytest.mark.asyncio
    async def test_find_search_results_answers_from_the_cache_without_an_api_key(
        self,
        duckduckgo_provider_mock: AsyncMock,
        wikipedia_provider_mock: AsyncMock,
        web_search_repository_mock: MagicMock,
    ) -> None:
        cached_results = [
            build_search_result(
                "https://cached.test/1", provider_name=SearchProviderName.TAVILY
            )
        ]
        getattr(
            web_search_repository_mock, FIND_CACHED_SEARCH
        ).return_value = WebSearchMapper().build_web_search(
            SearchProviderName.TAVILY, QUERY, 5, cached_results
        )
        search_service = build_search_service(
            duckduckgo_provider_mock, wikipedia_provider_mock
        )

        search_results = await search_service.find_search_results(
            QUERY, 5, [SearchProviderName.TAVILY]
        )

        assert search_results == cached_results

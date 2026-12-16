from collections.abc import Mapping, Sequence
from itertools import zip_longest

from arena.config.logging import get_logger
from arena.config.settings import WebSettings
from arena.database.database import Database
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.web.helper.source_url_helper import SourceUrlHelper
from arena.web.mapper.web_search_mapper import WebSearchMapper
from arena.web.models.search import SearchProviderName, SearchResultModel
from arena.web.repository.web_search import WebSearchRepository
from arena.web.search_providers.search_provider import SearchProvider

logger = get_logger(__name__)

# A provider failing with one of these is skipped while another provider answers.
SEARCH_SKIPPED_PROVIDER_ERROR_CODES = frozenset(
    {
        AppErrorCode.SEARCH_PROVIDER_REQUEST_FAILED,
        AppErrorCode.WEB_CACHE_MISS_IN_FROZEN_MODE,
    }
)


class SearchService:
    """
    Searches the web with one or several providers and returns one clean list, the
    same whichever providers answered. Each provider's answer is kept in the web
    cache, so a search is sent once. Stateless.
    """

    def __init__(
        self,
        web_settings: WebSettings,
        search_providers: Mapping[SearchProviderName, SearchProvider],
        database: Database,
        web_search_mapper: WebSearchMapper,
    ) -> None:
        """
        :param web_settings: Default providers, whether fact-check sites are hidden
            and whether only the cache answers
        :param search_providers: Every provider the app can ask, by name
        :param database: Database holding the web cache
        :param web_search_mapper: Converts cached searches to results and back
        """
        self._web_settings = web_settings
        self._search_providers = search_providers
        self._database = database
        self._web_search_mapper = web_search_mapper

    async def find_search_results(
        self,
        query: str,
        result_count: int,
        search_provider_names: Sequence[SearchProviderName] = (),
    ) -> list[SearchResultModel]:
        """
        Search the web and merge what the providers found.

        Several providers are merged by rank: every provider's best result first,
        then every provider's second. Results without an http(s) URL, a page already
        listed and, while the blocklist is on, fact-check sites are dropped; titles
        and snippets are trimmed. A provider's cached answer to the same search is
        used instead of asking it again. A provider that fails, or whose answer
        isn't cached in frozen mode, is skipped while another one answers, so a
        frozen rerun skips the providers the online run skipped.

        :param query: What to search for
        :param result_count: The most results to return
        :param search_provider_names: Providers to ask, in order; empty asks the
            configured ones
        :return: The results, best first, ranked from 1
        :raises AppException: the first provider's error when every provider
            fails: SEARCH_PROVIDER_REQUEST_FAILED when it can't answer,
            WEB_CACHE_MISS_IN_FROZEN_MODE when frozen mode is on and its answer
            isn't cached; SEARCH_PROVIDER_NOT_CONFIGURED when a provider that isn't
            cached needs an API key the settings lack; DATABASE_QUERY_FAILED when the
            cache can't be read or written
        """
        provider_names = (
            search_provider_names or self._web_settings.search_provider_names
        )
        result_lists = await self._list_provider_results(
            provider_names, query, result_count
        )
        search_results = self._merge_search_results(result_lists, result_count)
        logger.debug(
            "Search with {} found {} results",
            [provider_name.value for provider_name in provider_names],
            len(search_results),
        )
        return search_results

    async def _list_provider_results(
        self,
        provider_names: Sequence[SearchProviderName],
        query: str,
        result_count: int,
    ) -> list[list[SearchResultModel]]:
        """
        Ask each provider in turn, skipping one that fails while another answers.

        :raises AppException: the first skipped provider's error when no provider
            answered; any other error at once
        """
        result_lists: list[list[SearchResultModel]] = []
        first_error: AppException | None = None
        for provider_name in provider_names:
            try:
                result_lists.append(
                    await self._find_provider_results(
                        provider_name, query, result_count
                    )
                )
            except AppException as error:
                if error.error_code not in SEARCH_SKIPPED_PROVIDER_ERROR_CODES:
                    raise
                # The cause was logged where it was raised.
                logger.warning(
                    "Skipped {} in a search: it failed with {}",
                    provider_name,
                    error.error_code.name,
                )
                first_error = first_error or error
        if first_error is not None and not result_lists:
            raise first_error
        return result_lists

    async def _find_provider_results(
        self, provider_name: SearchProviderName, query: str, result_count: int
    ) -> list[SearchResultModel]:
        """Return one provider's answer from the web cache, or ask it and cache it."""
        async with self._database.transactional_scope() as db_session:
            web_search = await WebSearchRepository(
                db_session
            ).find_by_provider_name_and_query_and_result_count(
                provider_name.value, query, result_count
            )
        if web_search is not None:
            logger.debug("Answered the {} search from the web cache", provider_name)
            return self._web_search_mapper.build_search_results(web_search)
        self._raise_when_frozen(provider_name)
        search_results = await self._find_search_provider(
            provider_name
        ).find_search_results(query, result_count)
        async with self._database.transactional_scope() as db_session:
            await WebSearchRepository(db_session).save(
                self._web_search_mapper.build_web_search(
                    provider_name, query, result_count, search_results
                )
            )
        return search_results

    def _raise_when_frozen(self, provider_name: SearchProviderName) -> None:
        """
        Refuse to ask a provider while frozen mode is on.

        :raises AppException: WEB_CACHE_MISS_IN_FROZEN_MODE when it is on
        """
        if self._web_settings.is_frozen:
            logger.warning("Frozen mode: the {} search isn't cached", provider_name)
            raise AppException(
                AppErrorCode.WEB_CACHE_MISS_IN_FROZEN_MODE,
                details=[{"provider_name": provider_name.value}],
            )

    def _find_search_provider(
        self, provider_name: SearchProviderName
    ) -> SearchProvider:
        """
        Look up the provider to ask; one that needs an API key exists only with it.

        :raises AppException: SEARCH_PROVIDER_NOT_CONFIGURED when it has no key
        """
        search_provider = self._search_providers.get(provider_name)
        if search_provider is None:
            logger.warning("The {} search provider has no API key", provider_name)
            raise AppException(
                AppErrorCode.SEARCH_PROVIDER_NOT_CONFIGURED,
                details=[{"provider_name": provider_name.value}],
            )
        return search_provider

    def _merge_search_results(
        self, result_lists: list[list[SearchResultModel]], result_count: int
    ) -> list[SearchResultModel]:
        """Interleave the providers' results by rank, keep the usable ones, re-rank."""
        merged_results: list[SearchResultModel] = []
        seen_dedupe_keys: set[str] = set()
        for results_at_rank in zip_longest(*result_lists):
            for search_result in results_at_rank:
                if search_result is None:
                    continue
                cleaned_result = self._build_cleaned_result(
                    search_result, len(merged_results) + 1
                )
                if not self._is_kept(cleaned_result, seen_dedupe_keys):
                    continue
                merged_results.append(cleaned_result)
                if len(merged_results) == result_count:
                    return merged_results
        return merged_results

    def _is_kept(
        self, search_result: SearchResultModel, seen_dedupe_keys: set[str]
    ) -> bool:
        """Tell whether a result is kept; a kept result's key joins the seen ones."""
        if not SourceUrlHelper.is_http_url(search_result.source_url):
            return False
        if (
            self._web_settings.is_fact_check_blocklist_enabled
            and SourceUrlHelper.is_fact_check_url(search_result.source_url)
        ):
            return False
        dedupe_key = SourceUrlHelper.build_dedupe_key(search_result.source_url)
        if dedupe_key in seen_dedupe_keys:
            return False
        seen_dedupe_keys.add(dedupe_key)
        return True

    @staticmethod
    def _build_cleaned_result(
        search_result: SearchResultModel, rank: int
    ) -> SearchResultModel:
        """Return the result with trimmed text and its rank in the merged list."""
        return search_result.model_copy(
            update={
                "title": search_result.title.strip(),
                "source_url": search_result.source_url.strip(),
                "snippet": search_result.snippet.strip(),
                "rank": rank,
            }
        )

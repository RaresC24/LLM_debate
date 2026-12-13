from collections.abc import Mapping, Sequence
from itertools import zip_longest

from arena.config.logging import get_logger
from arena.config.settings import WebSettings
from arena.web.helper.source_url_helper import SourceUrlHelper
from arena.web.models.search import SearchProviderName, SearchResultModel
from arena.web.search_providers.search_provider import SearchProvider

logger = get_logger(__name__)


class SearchService:
    """
    Searches the web with one or several providers and returns one clean list, the
    same whichever providers answered. Stateless.
    """

    def __init__(
        self,
        web_settings: WebSettings,
        search_providers: Mapping[SearchProviderName, SearchProvider],
    ) -> None:
        """
        :param web_settings: Default providers and whether fact-check sites are hidden
        :param search_providers: Every provider the app can ask, by name
        """
        self._web_settings = web_settings
        self._search_providers = search_providers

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
        and snippets are trimmed.

        :param query: What to search for
        :param result_count: The most results to return
        :param search_provider_names: Providers to ask, in order; empty asks the
            configured ones
        :return: The results, best first, ranked from 1
        :raises AppException: SEARCH_PROVIDER_REQUEST_FAILED when a provider can't
            answer
        """
        provider_names = (
            search_provider_names or self._web_settings.search_provider_names
        )
        result_lists = [
            await self._search_providers[provider_name].find_search_results(
                query, result_count
            )
            for provider_name in provider_names
        ]
        search_results = self._merge_search_results(result_lists, result_count)
        logger.debug(
            "Search with {} found {} results",
            [provider_name.value for provider_name in provider_names],
            len(search_results),
        )
        return search_results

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

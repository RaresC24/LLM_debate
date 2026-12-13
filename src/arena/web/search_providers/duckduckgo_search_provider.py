import asyncio
from typing import Any

from ddgs import DDGS
from ddgs.exceptions import DDGSException

from arena.config.logging import get_logger
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.web.models.search import SearchProviderName, SearchResultModel
from arena.web.search_providers.search_provider import SearchProvider

logger = get_logger(__name__)

DUCKDUCKGO_BACKEND = "duckduckgo"
DUCKDUCKGO_TIMEOUT_SECONDS = 10
# ddgs reports an answer without results as an error with this message.
DUCKDUCKGO_NO_RESULTS_MESSAGE = "No results found."


class DuckDuckGoSearchProvider(SearchProvider):
    """
    Searches DuckDuckGo through the `ddgs` library; needs no API key.

    `ddgs` blocks and sends its requests with its own HTTP stack, so a search runs in
    a worker thread and its errors are translated here. Stateless; created once at
    startup.
    """

    async def find_search_results(
        self, query: str, result_count: int
    ) -> list[SearchResultModel]:
        """
        Search DuckDuckGo for a query.

        :param query: What to search for
        :param result_count: The most results to return
        :return: The results, best first, ranked from 1; empty when nothing matches
        :raises AppException: SEARCH_PROVIDER_REQUEST_FAILED when DuckDuckGo can't
            answer, rate limits included
        """
        try:
            raw_results = await asyncio.to_thread(
                self._find_raw_results_blocking, query, result_count
            )
        except DDGSException as error:
            if DUCKDUCKGO_NO_RESULTS_MESSAGE in str(error):
                logger.opt(exception=error).debug("DuckDuckGo found no results")
                return []
            logger.exception("Searching DuckDuckGo failed")
            raise AppException(
                AppErrorCode.SEARCH_PROVIDER_REQUEST_FAILED,
                details=[{"provider_name": SearchProviderName.DUCKDUCKGO.value}],
            ) from error
        return self._build_search_results(raw_results)

    @staticmethod
    def _find_raw_results_blocking(
        query: str, result_count: int
    ) -> list[dict[str, Any]]:
        """Ask DuckDuckGo, blocking the calling thread."""
        return DDGS(timeout=DUCKDUCKGO_TIMEOUT_SECONDS).text(
            query, max_results=result_count, backend=DUCKDUCKGO_BACKEND
        )

    @staticmethod
    def _build_search_results(
        raw_results: list[dict[str, Any]],
    ) -> list[SearchResultModel]:
        """Turn the `ddgs` results (`title`, `href`, `body`) into search results."""
        return [
            SearchResultModel(
                title=raw_result.get("title") or "",
                source_url=raw_result.get("href") or "",
                snippet=raw_result.get("body") or "",
                provider_name=SearchProviderName.DUCKDUCKGO,
                rank=rank,
            )
            for rank, raw_result in enumerate(raw_results, start=1)
        ]

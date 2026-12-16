from abc import ABC, abstractmethod

from arena.web.models.search import SearchResultModel


class SearchProvider(ABC):
    """
    A search engine behind the one interface every caller uses, so callers never
    know which engine answered.
    """

    @abstractmethod
    async def find_search_results(
        self, query: str, result_count: int
    ) -> list[SearchResultModel]:
        """
        Search the web for a query.

        :param query: What to search for
        :param result_count: The most results to return
        :return: The results, best first, ranked from 1; empty when nothing matches
        :raises AppException: SEARCH_PROVIDER_REQUEST_FAILED when the engine can't
            answer
        """

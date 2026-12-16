from collections.abc import Sequence

from arena.web.models.search import SearchProviderName, SearchResultModel
from arena.web.schemas.web_search import WebSearch


class WebSearchMapper:
    """
    Converts a provider's search results to a cached search and back.

    Stateless; created once at startup.
    """

    def build_web_search(
        self,
        provider_name: SearchProviderName,
        query: str,
        result_count: int,
        search_results: Sequence[SearchResultModel],
    ) -> WebSearch:
        """
        Build the cache row of one provider's answer.

        :param provider_name: Provider that answered
        :param query: What was searched for, as sent
        :param result_count: How many results were asked for
        :param search_results: What the provider returned, as it returned it
        :return: The row to save
        """
        return WebSearch(
            provider_name=provider_name.value,
            query=query,
            result_count=result_count,
            search_results=[
                search_result.model_dump(mode="json")
                for search_result in search_results
            ],
        )

    def build_search_results(self, web_search: WebSearch) -> list[SearchResultModel]:
        """
        Read the results back from a cached search.

        :param web_search: The cached search
        :return: The provider's results, in its order
        """
        return [
            SearchResultModel.model_validate(search_result)
            for search_result in web_search.search_results
        ]

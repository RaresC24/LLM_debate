import html
import re
from urllib.parse import quote

from pydantic import ValidationError

from arena.config.logging import get_logger
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.http_client import HttpClient
from arena.models.http import HttpMethod
from arena.web.models.search import SearchProviderName, SearchResultModel
from arena.web.models.wikipedia import (
    WikipediaSearchHitModel,
    WikipediaSearchResponseModel,
)
from arena.web.search_providers.search_provider import SearchProvider

logger = get_logger(__name__)

WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_ARTICLE_URL = "https://en.wikipedia.org/wiki/"
WIKIPEDIA_SEARCH_QUERY_PARAMS = {
    "action": "query",
    "list": "search",
    "srprop": "snippet",
    "format": "json",
    "formatversion": 2,
}
# Wikimedia refuses requests without a descriptive User-Agent.
WIKIPEDIA_USER_AGENT = "debate-arena (university research project)"
WIKIPEDIA_SNIPPET_TAG_PATTERN = re.compile(r"<[^>]+>")


class WikipediaSearchProvider(SearchProvider):
    """
    Searches English Wikipedia through the MediaWiki search API; needs no API key.
    Stateless; created once at startup.
    """

    def __init__(self, http_client: HttpClient) -> None:
        """
        :param http_client: Client that sends the search requests
        """
        self._http_client = http_client

    async def find_search_results(
        self, query: str, result_count: int
    ) -> list[SearchResultModel]:
        """
        Search Wikipedia articles for a query.

        :param query: What to search for
        :param result_count: The most results to return
        :return: The articles, best first, ranked from 1; empty when nothing matches
        :raises AppException: SEARCH_PROVIDER_REQUEST_FAILED when Wikipedia can't
            answer or answers in an unexpected shape
        """
        try:
            http_response = await self._http_client.send_request(
                HttpMethod.GET,
                WIKIPEDIA_API_URL,
                headers={"User-Agent": WIKIPEDIA_USER_AGENT},
                query_params={
                    **WIKIPEDIA_SEARCH_QUERY_PARAMS,
                    "srsearch": query,
                    "srlimit": result_count,
                },
            )
            search_response = WikipediaSearchResponseModel.model_validate(
                http_response.json_body
            )
        except (AppException, ValidationError) as error:
            logger.exception("Searching Wikipedia failed")
            raise AppException(
                AppErrorCode.SEARCH_PROVIDER_REQUEST_FAILED,
                details=[{"provider_name": SearchProviderName.WIKIPEDIA.value}],
            ) from error
        return [
            self._build_search_result(search_hit, rank)
            for rank, search_hit in enumerate(search_response.query.search, start=1)
        ]

    @staticmethod
    def _build_search_result(
        search_hit: WikipediaSearchHitModel, rank: int
    ) -> SearchResultModel:
        """Turn one article of the answer into a search result with its URL."""
        return SearchResultModel(
            title=search_hit.title,
            source_url=WIKIPEDIA_ARTICLE_URL
            + quote(search_hit.title.replace(" ", "_")),
            snippet=html.unescape(
                WIKIPEDIA_SNIPPET_TAG_PATTERN.sub("", search_hit.snippet)
            ),
            provider_name=SearchProviderName.WIKIPEDIA,
            rank=rank,
        )

from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from arena.config.logging import get_logger
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.web.schemas.web_search import WebSearch

logger = get_logger(__name__)


class WebSearchRepository:
    """Reads and writes the `web_searches` table; built per transaction."""

    def __init__(self, db_session: AsyncSession) -> None:
        """
        :param db_session: Session of the current transaction
        """
        self.db = db_session

    async def find_by_provider_name_and_query_and_result_count(
        self, provider_name: str, query: str, result_count: int
    ) -> WebSearch | None:
        """
        Find a provider's cached answer to a search.

        :param provider_name: Provider that answered
        :param query: What was searched for, as sent
        :param result_count: How many results were asked for
        :return: The cached search; None when it was never sent
        :raises AppException: DATABASE_QUERY_FAILED when the query fails
        """
        statement = select(WebSearch).where(
            WebSearch.provider_name == provider_name,
            WebSearch.query == query,
            WebSearch.result_count == result_count,
        )
        try:
            return (await self.db.execute(statement)).scalar_one_or_none()
        except SQLAlchemyError as error:
            logger.exception("Finding the cached web search failed")
            raise AppException(AppErrorCode.DATABASE_QUERY_FAILED) from error

    async def save(self, web_search: WebSearch) -> None:
        """
        Insert a search, unless the same search was cached meanwhile.

        Two identical searches can run at once; the first to commit is kept.

        :param web_search: The search to cache
        :raises AppException: DATABASE_QUERY_FAILED when the insert fails
        """
        statement = (
            insert(WebSearch)
            .values(
                provider_name=web_search.provider_name,
                query=web_search.query,
                result_count=web_search.result_count,
                search_results=web_search.search_results,
            )
            .on_conflict_do_nothing(
                index_elements=["provider_name", "query", "result_count"]
            )
        )
        try:
            await self.db.execute(statement)
        except SQLAlchemyError as error:
            logger.exception("Saving the web search failed")
            raise AppException(AppErrorCode.DATABASE_QUERY_FAILED) from error

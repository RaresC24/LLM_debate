from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from arena.config.logging import get_logger
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.web.schemas.web_page import WebPage

logger = get_logger(__name__)


class WebPageRepository:
    """Reads and writes the `web_pages` table; built per transaction."""

    def __init__(self, db_session: AsyncSession) -> None:
        """
        :param db_session: Session of the current transaction
        """
        self.db = db_session

    async def find_by_source_url(self, source_url: str) -> WebPage | None:
        """
        Find the cached page of a URL.

        :param source_url: URL the page was asked for by, before redirects
        :return: The cached page; None when it was never fetched
        :raises AppException: DATABASE_QUERY_FAILED when the query fails
        """
        statement = select(WebPage).where(WebPage.source_url == source_url)
        try:
            return (await self.db.execute(statement)).scalar_one_or_none()
        except SQLAlchemyError as error:
            logger.exception("Finding the cached web page failed")
            raise AppException(AppErrorCode.DATABASE_QUERY_FAILED) from error

    async def save(self, web_page: WebPage) -> None:
        """
        Insert a page, unless the same URL was cached meanwhile.

        Two fetches of one URL can run at once; the first to commit is kept.

        :param web_page: The page to cache
        :raises AppException: DATABASE_QUERY_FAILED when the insert fails
        """
        statement = (
            insert(WebPage)
            .values(
                source_url=web_page.source_url,
                final_url=web_page.final_url,
                title=web_page.title,
                text=web_page.text,
                published_on=web_page.published_on,
                content_type=web_page.content_type,
                fetched_at=web_page.fetched_at,
            )
            .on_conflict_do_nothing(index_elements=["source_url"])
        )
        try:
            await self.db.execute(statement)
        except SQLAlchemyError as error:
            logger.exception("Saving the web page failed")
            raise AppException(AppErrorCode.DATABASE_QUERY_FAILED) from error

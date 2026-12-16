from datetime import UTC

from arena.web.models.page import PageContentType, PageModel
from arena.web.schemas.web_page import WebPage


class WebPageMapper:
    """
    Converts a fetched page to a cached page and back.

    Stateless; created once at startup.
    """

    def build_web_page(self, page: PageModel, final_url: str) -> WebPage:
        """
        Build the cache row of a fetched page.

        :param page: The page as extracted
        :param final_url: Address the page was read from, after redirects
        :return: The row to save
        """
        return WebPage(
            source_url=page.source_url,
            final_url=final_url,
            title=page.title,
            text=page.text,
            published_on=page.published_on,
            content_type=page.content_type.value,
            fetched_at=page.fetched_at.astimezone(UTC),
        )

    def build_page(self, web_page: WebPage) -> PageModel:
        """
        Read a page back from the cache.

        SQLite keeps no time zone; times are written in UTC, so UTC is put back.

        :param web_page: The cached page
        :return: The page as it was extracted
        """
        return PageModel(
            source_url=web_page.source_url,
            title=web_page.title,
            text=web_page.text,
            published_on=web_page.published_on,
            content_type=PageContentType(web_page.content_type),
            fetched_at=web_page.fetched_at.replace(tzinfo=UTC),
        )

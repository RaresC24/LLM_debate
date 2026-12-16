from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial

from arena.config.logging import get_logger
from arena.config.settings import WebSettings
from arena.database.database import Database
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.web.helper.page_extractor import PageExtractor
from arena.web.helper.public_web_client import PublicWebClient
from arena.web.helper.source_url_helper import SourceUrlHelper
from arena.web.mapper.web_page_mapper import WebPageMapper
from arena.web.models.page import PageContentType, PageModel
from arena.web.repository.web_page import WebPageRepository
from arena.web.services.crawl_policy import CrawlPolicy

logger = get_logger(__name__)


class PageService:
    """
    Fetches web pages for the verifier and the research step: politely, only from
    allowed addresses, and as readable text. Each page is kept in the web cache, so
    it is downloaded once. Stateless.
    """

    def __init__(
        self,
        web_settings: WebSettings,
        public_web_client: PublicWebClient,
        crawl_policy: CrawlPolicy,
        page_extractor: PageExtractor,
        database: Database,
        web_page_mapper: WebPageMapper,
    ) -> None:
        """
        :param web_settings: Whether fact-check sites are left out and whether only
            the cache answers
        :param public_web_client: Client that downloads from public addresses only
        :param crawl_policy: The app's robots.txt rules and per-host turns
        :param page_extractor: Turns a downloaded page into its text
        :param database: Database holding the web cache
        :param web_page_mapper: Converts cached pages to pages and back
        """
        self._web_settings = web_settings
        self._public_web_client = public_web_client
        self._crawl_policy = crawl_policy
        self._page_extractor = page_extractor
        self._database = database
        self._web_page_mapper = web_page_mapper

    async def fetch_page(self, source_url: str) -> PageModel:
        """
        Return a page's text, title and publication date, from the web cache or
        downloaded.

        Every hop of a redirect must be an http(s) URL of a public host, allowed by
        its site's robots.txt and, while the blocklist is on, not a fact-check site;
        a cached page is refused too when its URL, or the address it was read from,
        is a blocked fact-check site. Each hop's host gets one request at a time,
        with a pause between them.

        :param source_url: URL of the page
        :return: The page's text and metadata
        :raises AppException: PAGE_URL_NOT_ALLOWED when a hop's address is refused;
            PAGE_BLOCKED_BY_ROBOTS when robots.txt disallows a hop;
            PAGE_CONTENT_UNSUPPORTED when the page is neither HTML nor PDF, or too
            large; PAGE_TEXT_NOT_FOUND when it has no readable text;
            WEB_CACHE_MISS_IN_FROZEN_MODE when frozen mode is on and the page isn't
            cached; EXTERNAL_SERVICE_UNREACHABLE when the site can't be reached;
            EXTERNAL_REQUEST_FAILED when it answers an error, or redirects too often
            or without a location; DATABASE_QUERY_FAILED when the cache can't be
            read or written
        """
        self._raise_when_fact_check_site_blocked(source_url)
        cached_page = await self._find_cached_page(source_url)
        if cached_page is not None:
            return cached_page
        self._raise_when_frozen(source_url)
        return await self._fetch_live_page(source_url)

    async def fetch_page_html(self, source_url: str) -> str:
        """
        Download a page's HTML as served, for the markup its text leaves out, such
        as a fact check's ClaimReview block.

        The checks of `fetch_page` apply to every hop (blocklist, public address,
        robots.txt, host turns). The HTML isn't cached, so frozen mode refuses it.

        :param source_url: URL of the page
        :return: The page's HTML
        :raises AppException: PAGE_URL_NOT_ALLOWED when a hop's address is refused;
            PAGE_BLOCKED_BY_ROBOTS when robots.txt disallows a hop;
            PAGE_CONTENT_UNSUPPORTED when the page isn't HTML, or is too large;
            WEB_CACHE_MISS_IN_FROZEN_MODE when frozen mode is on;
            EXTERNAL_SERVICE_UNREACHABLE when the site can't be reached;
            EXTERNAL_REQUEST_FAILED when it answers an error, or redirects too often
            or without a location
        """
        self._raise_when_fact_check_site_blocked(source_url)
        self._raise_when_frozen(source_url)
        http_response = await self._public_web_client.fetch_response(
            source_url, partial(self._guard_hop, [])
        )
        content_type = self._page_extractor.find_content_type(source_url, http_response)
        if content_type is not PageContentType.HTML:
            logger.warning("Refused {}: a PDF has no HTML markup", source_url)
            raise AppException(
                AppErrorCode.PAGE_CONTENT_UNSUPPORTED, details=[{"url": source_url}]
            )
        return http_response.text

    async def _find_cached_page(self, source_url: str) -> PageModel | None:
        """
        Return the cached page of a URL; None when it was never fetched.

        :raises AppException: PAGE_URL_NOT_ALLOWED when the page was read from a
            fact-check site and the blocklist is on
        """
        async with self._database.transactional_scope() as db_session:
            web_page = await WebPageRepository(db_session).find_by_source_url(
                source_url
            )
        if web_page is None:
            return None
        self._raise_when_fact_check_site_blocked(web_page.final_url)
        logger.debug("Answered {} from the web cache", source_url)
        return self._web_page_mapper.build_page(web_page)

    async def _fetch_live_page(self, source_url: str) -> PageModel:
        """Download a page, extract it and cache it with the address it came from."""
        hop_urls: list[str] = []
        http_response = await self._public_web_client.fetch_response(
            source_url, partial(self._guard_hop, hop_urls)
        )
        page = await self._page_extractor.extract_page(source_url, http_response)
        async with self._database.transactional_scope() as db_session:
            await WebPageRepository(db_session).save(
                self._web_page_mapper.build_web_page(page, final_url=hop_urls[-1])
            )
        return page

    @asynccontextmanager
    async def _guard_hop(
        self, hop_urls: list[str], hop_url: str
    ) -> AsyncIterator[None]:
        """
        Refuse a fact-check site while the blocklist is on and a URL its site's
        robots.txt disallows, then record the hop and hold its host while its
        request runs.

        robots.txt is read before the host is held, so a held host never waits on
        its own robots.txt request.

        :raises AppException: PAGE_URL_NOT_ALLOWED for a blocked fact-check site;
            PAGE_BLOCKED_BY_ROBOTS when robots.txt disallows the URL
        """
        self._raise_when_fact_check_site_blocked(hop_url)
        if not await self._crawl_policy.is_fetch_allowed(hop_url):
            logger.warning("Refused {}: robots.txt disallows it", hop_url)
            raise AppException(
                AppErrorCode.PAGE_BLOCKED_BY_ROBOTS, details=[{"url": hop_url}]
            )
        hop_urls.append(hop_url)
        async with self._crawl_policy.hold_host_turn(hop_url):
            yield

    def _raise_when_fact_check_site_blocked(self, source_url: str) -> None:
        """
        Refuse a fact-check site while the blocklist is on.

        :raises AppException: PAGE_URL_NOT_ALLOWED when it is one
        """
        if (
            self._web_settings.is_fact_check_blocklist_enabled
            and SourceUrlHelper.is_fact_check_url(source_url)
        ):
            logger.warning("Refused {}: a fact-check site", source_url)
            raise AppException(
                AppErrorCode.PAGE_URL_NOT_ALLOWED, details=[{"url": source_url}]
            )

    def _raise_when_frozen(self, source_url: str) -> None:
        """
        Refuse to download a page while frozen mode is on.

        :raises AppException: WEB_CACHE_MISS_IN_FROZEN_MODE when it is on
        """
        if self._web_settings.is_frozen:
            logger.warning("Frozen mode: {} isn't cached", source_url)
            raise AppException(
                AppErrorCode.WEB_CACHE_MISS_IN_FROZEN_MODE,
                details=[{"url": source_url}],
            )

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from arena.config.logging import get_logger
from arena.config.settings import WebSettings
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.web.helper.page_extractor import PageExtractor
from arena.web.helper.public_web_client import PublicWebClient
from arena.web.helper.source_url_helper import SourceUrlHelper
from arena.web.models.page import PageModel
from arena.web.services.crawl_policy import CrawlPolicy

logger = get_logger(__name__)


class PageService:
    """
    Fetches web pages for the verifier and the research step: politely, only from
    allowed addresses, and as readable text. Stateless.
    """

    def __init__(
        self,
        web_settings: WebSettings,
        public_web_client: PublicWebClient,
        crawl_policy: CrawlPolicy,
        page_extractor: PageExtractor,
    ) -> None:
        """
        :param web_settings: Whether fact-check sites are left out
        :param public_web_client: Client that downloads from public addresses only
        :param crawl_policy: The app's robots.txt rules and per-host turns
        :param page_extractor: Turns a downloaded page into its text
        """
        self._web_settings = web_settings
        self._public_web_client = public_web_client
        self._crawl_policy = crawl_policy
        self._page_extractor = page_extractor

    async def fetch_page(self, source_url: str) -> PageModel:
        """
        Download a page and extract its text, title and publication date.

        Every hop of a redirect must be an http(s) URL of a public host, allowed by
        its site's robots.txt and, while the blocklist is on, not a fact-check site.
        Each hop's host gets one request at a time, with a pause between them.

        :param source_url: URL of the page
        :return: The page's text and metadata
        :raises AppException: PAGE_URL_NOT_ALLOWED when a hop's address is refused;
            PAGE_BLOCKED_BY_ROBOTS when robots.txt disallows a hop;
            PAGE_CONTENT_UNSUPPORTED when the page is neither HTML nor PDF, or too
            large; PAGE_TEXT_NOT_FOUND when it has no readable text;
            EXTERNAL_SERVICE_UNREACHABLE when the site can't be reached;
            EXTERNAL_REQUEST_FAILED when it answers an error, or redirects too often
            or without a location
        """
        http_response = await self._public_web_client.fetch_response(
            source_url, self._guard_hop
        )
        return await self._page_extractor.extract_page(source_url, http_response)

    @asynccontextmanager
    async def _guard_hop(self, hop_url: str) -> AsyncIterator[None]:
        """
        Refuse a fact-check site while the blocklist is on and a URL its site's
        robots.txt disallows, then hold the hop's host while its request runs.

        robots.txt is read before the host is held, so a held host never waits on
        its own robots.txt request.

        :raises AppException: PAGE_URL_NOT_ALLOWED for a blocked fact-check site;
            PAGE_BLOCKED_BY_ROBOTS when robots.txt disallows the URL
        """
        if (
            self._web_settings.is_fact_check_blocklist_enabled
            and SourceUrlHelper.is_fact_check_url(hop_url)
        ):
            logger.warning("Refused {}: a fact-check site", hop_url)
            raise AppException(
                AppErrorCode.PAGE_URL_NOT_ALLOWED, details=[{"url": hop_url}]
            )
        if not await self._crawl_policy.is_fetch_allowed(hop_url):
            logger.warning("Refused {}: robots.txt disallows it", hop_url)
            raise AppException(
                AppErrorCode.PAGE_BLOCKED_BY_ROBOTS, details=[{"url": hop_url}]
            )
        async with self._crawl_policy.hold_host_turn(hop_url):
            yield

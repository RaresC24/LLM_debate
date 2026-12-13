import asyncio
import time
from collections import defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from urllib.robotparser import RobotFileParser

import httpx

from arena.config.logging import get_logger
from arena.models.http import HttpResponseModel
from arena.web.constants.web_constants import WEB_USER_AGENT
from arena.web.helper.public_web_client import PublicWebClient

logger = get_logger(__name__)

CRAWL_HOST_MIN_PAUSE_SECONDS = 1.0
# A site's crawl-delay is obeyed up to this; a longer one would stall a debate.
CRAWL_HOST_MAX_PAUSE_SECONDS = 10.0
ROBOTS_PATH = "/robots.txt"
ROBOTS_ACCEPTED_STATUS_CODES = range(400, 600)
# A rate-limited site is treated like one that fails, as major crawlers do.
ROBOTS_DISALLOW_ALL_STATUS_CODES = frozenset({401, 403, 429})
ROBOTS_FOUND_STATUS_CODES = range(200, 300)
# The rules a site that refuses access or fails gets; an empty file allows all.
ROBOTS_DISALLOW_ALL_LINES = ("User-agent: *", "Disallow: /")
ROBOTS_SERVER_ERROR_STATUS = 500
# Rules past this size are ignored, as major crawlers do; parsing runs on the loop.
ROBOTS_MAX_CHARS = 500_000


class CrawlPolicy:
    """
    Keeps page fetching polite: obeys each site's robots.txt, and sends one request
    at a time to a host, with a pause between them.

    App-wide singleton created at startup: for the life of the process it remembers
    each site's robots.txt and when each host was last asked.
    """

    def __init__(self, public_web_client: PublicWebClient) -> None:
        """
        :param public_web_client: Client that downloads the robots.txt files
        """
        self._public_web_client = public_web_client
        self._robots_parsers: dict[str, RobotFileParser] = {}
        self._robots_locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._host_locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._host_request_times: dict[str, float] = {}

    async def is_fetch_allowed(self, source_url: str) -> bool:
        """
        Tell whether the site's robots.txt lets the app fetch a URL.

        Each site's robots.txt is downloaded once and kept for the life of the
        process. A missing one (404, or another 4xx than 401, 403 and 429) allows
        everything; 401, 403, 429 or a server error disallows everything.

        :param source_url: URL to fetch
        :return: True when the app may fetch it
        :raises AppException: PAGE_URL_NOT_ALLOWED, EXTERNAL_SERVICE_UNREACHABLE or
            EXTERNAL_REQUEST_FAILED when robots.txt can't be requested
        """
        robots_parser = await self._get_robots_parser(source_url)
        return robots_parser.can_fetch(WEB_USER_AGENT, source_url)

    @asynccontextmanager
    async def hold_host_turn(self, source_url: str) -> AsyncIterator[None]:
        """
        Wait until the URL's host is free and its pause has passed, then hold the
        host while the caller sends its request.

        The pause is the site's robots.txt crawl-delay once it is known, between
        CRAWL_HOST_MIN_PAUSE_SECONDS and CRAWL_HOST_MAX_PAUSE_SECONDS.

        :param source_url: URL about to be requested
        :return: A context that holds the host until it exits
        """
        host = httpx.URL(source_url).host
        async with self._host_locks[host]:
            await self._wait_for_host_pause(source_url, host)
            try:
                yield
            finally:
                self._host_request_times[host] = time.monotonic()

    async def _get_robots_parser(self, source_url: str) -> RobotFileParser:
        """Return the site's robots.txt rules, downloading them on first use."""
        site_origin = self._get_site_origin(source_url)
        async with self._robots_locks[site_origin]:
            if site_origin not in self._robots_parsers:
                robots_url = site_origin + ROBOTS_PATH
                http_response = await self._public_web_client.fetch_response(
                    robots_url, accepted_status_codes=ROBOTS_ACCEPTED_STATUS_CODES
                )
                self._robots_parsers[site_origin] = self._build_robots_parser(
                    http_response
                )
        return self._robots_parsers[site_origin]

    @staticmethod
    def _build_robots_parser(http_response: HttpResponseModel) -> RobotFileParser:
        """Build the rules from a robots.txt answer, whatever its status."""
        if (
            http_response.status_code in ROBOTS_DISALLOW_ALL_STATUS_CODES
            or http_response.status_code >= ROBOTS_SERVER_ERROR_STATUS
        ):
            robots_lines: list[str] = list(ROBOTS_DISALLOW_ALL_LINES)
        elif http_response.status_code not in ROBOTS_FOUND_STATUS_CODES:
            robots_lines = []
        else:
            robots_lines = http_response.text[:ROBOTS_MAX_CHARS].splitlines()
        robots_parser = RobotFileParser()
        robots_parser.parse(robots_lines)
        return robots_parser

    async def _wait_for_host_pause(self, source_url: str, host: str) -> None:
        """Sleep until the host's pause since its last request has passed."""
        last_request_time = self._host_request_times.get(host)
        if last_request_time is None:
            return
        pause_seconds = min(
            max(self._find_crawl_delay(source_url), CRAWL_HOST_MIN_PAUSE_SECONDS),
            CRAWL_HOST_MAX_PAUSE_SECONDS,
        )
        remaining_seconds = last_request_time + pause_seconds - time.monotonic()
        if remaining_seconds > 0:
            await asyncio.sleep(remaining_seconds)

    def _find_crawl_delay(self, source_url: str) -> float:
        """Return the crawl-delay the site's known robots.txt sets; 0 when none."""
        robots_parser = self._robots_parsers.get(self._get_site_origin(source_url))
        crawl_delay = (
            robots_parser.crawl_delay(WEB_USER_AGENT) if robots_parser else None
        )
        return float(crawl_delay or 0)

    @staticmethod
    def _get_site_origin(source_url: str) -> str:
        """Return the scheme, host and port robots.txt rules apply to."""
        url = httpx.URL(source_url)
        return str(url.copy_with(path="/", query=None, fragment=None)).rstrip("/")

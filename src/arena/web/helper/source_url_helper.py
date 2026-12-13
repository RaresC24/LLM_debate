import re
from urllib.parse import urlencode

import httpx

from arena.config.logging import get_logger

logger = get_logger(__name__)

# Sites whose pages are published fact checks; hidden while the blocklist is on, so an
# evaluation on fact-checked claims can't read the answers. "host/path" entries block
# only that section of a site.
FACT_CHECK_SITES = (
    "africacheck.org",
    "checkyourfact.com",
    "climatefeedback.org",
    "factcheck.afp.com",
    "factcheck.org",
    "factly.in",
    "fullfact.org",
    "healthfeedback.org",
    "leadstories.com",
    "politifact.com",
    "sciencefeedback.co",
    "snopes.com",
    "truthorfiction.com",
    "apnews.com/hub/ap-fact-check",
    "reuters.com/fact-check",
    "usatoday.com/story/news/factcheck",
)
HTTP_URL_SCHEMES = frozenset({"http", "https"})
TRACKING_QUERY_PARAM_PREFIX = "utm_"
TRACKING_QUERY_PARAMS = frozenset({"fbclid", "gclid", "msclkid"})
WWW_HOST_PREFIX = "www."
REPEATED_SLASHES_PATTERN = re.compile(r"/{2,}")


class SourceUrlHelper:
    """
    Checks and compares the URLs of web pages; holds no state.

    URLs are read the way httpx sends them (lowercase scheme and host, IDNA host,
    no `.` or `..` path segments, percent-escapes decoded in the path), so a check
    sees the same address the request goes to.
    """

    @classmethod
    def is_http_url(cls, source_url: str) -> bool:
        """
        Tell whether a URL points to a web page: http or https, with a host.

        :param source_url: URL to check
        :return: True when it is an http(s) URL with a host
        """
        url = cls._parse_url(source_url)
        return url is not None and url.scheme in HTTP_URL_SCHEMES and bool(url.host)

    @classmethod
    def build_dedupe_key(cls, source_url: str) -> str:
        """
        Build the key two URLs of the same page share.

        The scheme, a leading `www.`, the fragment, a trailing slash and tracking
        parameters (`utm_*`, click ids) are left out; the host is lowercased.

        :param source_url: URL of the page
        :return: The key, e.g. `example.com/news/article?id=7`; the URL itself,
            trimmed, when it can't be parsed
        """
        url = cls._parse_url(source_url)
        if url is None:
            return source_url.strip()
        kept_query_params = [
            (name, value)
            for name, value in url.params.multi_items()
            if not cls._is_tracking_query_param(name)
        ]
        dedupe_key = cls._get_host(url) + url.path.rstrip("/")
        if kept_query_params:
            dedupe_key += "?" + urlencode(kept_query_params)
        return dedupe_key

    @classmethod
    def is_fact_check_url(cls, source_url: str) -> bool:
        """
        Tell whether a URL belongs to a fact-check site of `FACT_CHECK_SITES`.

        :param source_url: URL to check
        :return: True when its host, or its host and path, match a listed site;
            False for a URL that can't be parsed
        """
        url = cls._parse_url(source_url)
        if url is None:
            return False
        host = cls._get_host(url)
        path = REPEATED_SLASHES_PATTERN.sub("/", url.path).lower()
        for fact_check_site in FACT_CHECK_SITES:
            site_host, _, site_path = fact_check_site.partition("/")
            is_host_matched = host == site_host or host.endswith("." + site_host)
            if is_host_matched and path.startswith("/" + site_path):
                return True
        return False

    @staticmethod
    def _parse_url(source_url: str) -> httpx.URL | None:
        """Parse a URL as httpx sends it; None when it can't be parsed."""
        try:
            return httpx.URL(source_url.strip())
        except httpx.InvalidURL:
            logger.opt(exception=True).debug("{} isn't a valid URL", source_url)
            return None

    @staticmethod
    def _get_host(url: httpx.URL) -> str:
        """Return the URL's host without a trailing dot or a leading `www.`."""
        return url.host.rstrip(".").removeprefix(WWW_HOST_PREFIX)

    @staticmethod
    def _is_tracking_query_param(name: str) -> bool:
        """Tell whether a query parameter only tracks the visitor."""
        lowered_name = name.lower()
        return (
            lowered_name.startswith(TRACKING_QUERY_PARAM_PREFIX)
            or lowered_name in TRACKING_QUERY_PARAMS
        )

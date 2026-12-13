from urllib.parse import parse_qsl, urlencode, urlsplit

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


class SourceUrlHelper:
    """Checks and compares the URLs of web pages; holds no state."""

    @staticmethod
    def is_http_url(source_url: str) -> bool:
        """
        Tell whether a URL points to a web page: http or https, with a host.

        :param source_url: URL to check
        :return: True when it is an http(s) URL with a host
        """
        split_url = urlsplit(source_url)
        return split_url.scheme.lower() in HTTP_URL_SCHEMES and bool(split_url.hostname)

    @classmethod
    def build_dedupe_key(cls, source_url: str) -> str:
        """
        Build the key two URLs of the same page share.

        The scheme, a leading `www.`, the fragment, a trailing slash and tracking
        parameters (`utm_*`, click ids) are left out; the host is lowercased.

        :param source_url: URL of the page
        :return: The key, e.g. `example.com/news/article?id=7`
        """
        split_url = urlsplit(source_url)
        kept_query_params = [
            (name, value)
            for name, value in parse_qsl(split_url.query, keep_blank_values=True)
            if not cls._is_tracking_query_param(name)
        ]
        dedupe_key = cls._get_host(source_url) + split_url.path.rstrip("/")
        if kept_query_params:
            dedupe_key += "?" + urlencode(kept_query_params)
        return dedupe_key

    @classmethod
    def is_fact_check_url(cls, source_url: str) -> bool:
        """
        Tell whether a URL belongs to a fact-check site of `FACT_CHECK_SITES`.

        :param source_url: URL to check
        :return: True when its host, or its host and path, match a listed site
        """
        host = cls._get_host(source_url)
        path = urlsplit(source_url).path
        for fact_check_site in FACT_CHECK_SITES:
            site_host, _, site_path = fact_check_site.partition("/")
            is_host_matched = host == site_host or host.endswith("." + site_host)
            if is_host_matched and path.startswith("/" + site_path):
                return True
        return False

    @staticmethod
    def _get_host(source_url: str) -> str:
        """Return the lowercased host of a URL, without a leading `www.`."""
        host = (urlsplit(source_url).hostname or "").lower()
        return host.removeprefix(WWW_HOST_PREFIX)

    @staticmethod
    def _is_tracking_query_param(name: str) -> bool:
        """Tell whether a query parameter only tracks the visitor."""
        lowered_name = name.lower()
        return (
            lowered_name.startswith(TRACKING_QUERY_PARAM_PREFIX)
            or lowered_name in TRACKING_QUERY_PARAMS
        )

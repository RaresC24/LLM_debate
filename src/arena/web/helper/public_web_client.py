import asyncio
import ipaddress
import socket
from collections.abc import Callable, Collection
from contextlib import AbstractAsyncContextManager, nullcontext

import httpx

from arena.config.logging import get_logger
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.http_client import HttpClient
from arena.models.http import HttpMethod, HttpResponseModel
from arena.web.constants.web_constants import WEB_USER_AGENT

logger = get_logger(__name__)

WEB_MAX_REDIRECTS = 5
WEB_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})
WEB_URL_SCHEMES = frozenset({"http", "https"})
WEB_DEFAULT_PORTS = {"http": 80, "https": 443}
WEB_MAX_PORT = 65535

HopGuard = Callable[[str], AbstractAsyncContextManager[None]]


class PublicWebClient:
    """
    Sends GET requests to public web addresses only, through the shared HTTP
    client, following redirects itself so that every hop is checked.

    The verifier asks for URLs it read in web pages, so a page could steer it to the
    app's own services (Qdrant, the model server) or a cloud metadata address: a
    host that resolves to a loopback, private, link-local or other non-public
    address is refused. The host is resolved just before the request, so a DNS
    answer that changes in between is not caught. Stateless; created once at
    startup.
    """

    def __init__(self, http_client: HttpClient) -> None:
        """
        :param http_client: Client that sends the requests
        """
        self._http_client = http_client

    async def fetch_response(
        self,
        source_url: str,
        hop_guard: HopGuard | None = None,
        accepted_status_codes: Collection[int] = (),
    ) -> HttpResponseModel:
        """
        Send a GET to a URL, following up to WEB_MAX_REDIRECTS redirects.

        Each hop is read the way httpx sends it (lowercase scheme and host, no dot
        segments), checked, and requested inside `hop_guard`, which gets that form.

        :param source_url: URL to download
        :param hop_guard: Opens a context around each hop's request, given the
            hop's URL; it raises to refuse the hop (e.g. robots.txt) and can hold
            the host while the request runs
        :param accepted_status_codes: Non-2xx statuses returned instead of raised
        :return: The answer of the last hop
        :raises AppException: PAGE_URL_NOT_ALLOWED when a hop isn't an http(s) URL
            of a public host; EXTERNAL_SERVICE_UNREACHABLE when a host can't be
            resolved or reached; EXTERNAL_REQUEST_FAILED when a request fails,
            answers an error, or redirects too often or without a location; and
            whatever `hop_guard` raises
        """
        hop_url = self._build_hop_url(source_url)
        for _ in range(WEB_MAX_REDIRECTS + 1):
            await self._raise_when_address_not_public(hop_url)
            async with hop_guard(str(hop_url)) if hop_guard else nullcontext():
                http_response = await self._http_client.send_request(
                    HttpMethod.GET,
                    str(hop_url),
                    headers={"User-Agent": WEB_USER_AGENT},
                    accepted_status_codes={
                        *WEB_REDIRECT_STATUS_CODES,
                        *accepted_status_codes,
                    },
                )
            if http_response.status_code not in WEB_REDIRECT_STATUS_CODES:
                return http_response
            hop_url = self._build_redirect_url(hop_url, http_response)
        logger.error("{} redirected more than {} times", source_url, WEB_MAX_REDIRECTS)
        raise AppException(
            AppErrorCode.EXTERNAL_REQUEST_FAILED,
            details=[{"method": HttpMethod.GET.value, "url": source_url}],
        )

    @staticmethod
    def _build_hop_url(url_text: str, base_url: httpx.URL | None = None) -> httpx.URL:
        """
        Parse a hop's URL, resolved against the previous hop for a redirect.

        :raises AppException: PAGE_URL_NOT_ALLOWED when it isn't a valid http(s)
            URL with a host and a port in range
        """
        try:
            hop_url = base_url.join(url_text) if base_url else httpx.URL(url_text)
        except httpx.InvalidURL as error:
            logger.exception("Refused {}: not a valid URL", url_text)
            raise AppException(
                AppErrorCode.PAGE_URL_NOT_ALLOWED, details=[{"url": url_text}]
            ) from error
        is_port_valid = hop_url.port is None or 0 < hop_url.port <= WEB_MAX_PORT
        if (
            hop_url.scheme not in WEB_URL_SCHEMES
            or not hop_url.host
            or not is_port_valid
        ):
            logger.warning("Refused {}: not an http(s) URL with a host", url_text)
            raise AppException(
                AppErrorCode.PAGE_URL_NOT_ALLOWED, details=[{"url": url_text}]
            )
        return hop_url

    @classmethod
    def _build_redirect_url(
        cls, hop_url: httpx.URL, http_response: HttpResponseModel
    ) -> httpx.URL:
        """
        Return where a redirect points.

        :raises AppException: EXTERNAL_REQUEST_FAILED when it names no location;
            PAGE_URL_NOT_ALLOWED when the location isn't a valid http(s) URL
        """
        location = http_response.headers.get("location")
        if not location:
            logger.error("{} redirected without a location", hop_url)
            raise AppException(
                AppErrorCode.EXTERNAL_REQUEST_FAILED,
                details=[
                    {
                        "method": HttpMethod.GET.value,
                        "url": str(hop_url),
                        "status_code": http_response.status_code,
                    }
                ],
            )
        return cls._build_hop_url(location, base_url=hop_url)

    async def _raise_when_address_not_public(self, hop_url: httpx.URL) -> None:
        """
        Refuse a URL whose host resolves to a non-public address.

        :raises AppException: PAGE_URL_NOT_ALLOWED when an address isn't public;
            EXTERNAL_SERVICE_UNREACHABLE when the host can't be resolved
        """
        port = hop_url.port or WEB_DEFAULT_PORTS[hop_url.scheme]
        try:
            address_infos = await asyncio.get_running_loop().getaddrinfo(
                hop_url.host, port, type=socket.SOCK_STREAM
            )
        except (OSError, UnicodeError) as error:
            # The resolver's traceback adds nothing to the error's type and text.
            logger.error("Resolving the host of {} failed: {!r}", hop_url, error)
            raise AppException(
                AppErrorCode.EXTERNAL_SERVICE_UNREACHABLE,
                details=[{"url": str(hop_url)}],
            ) from error
        host_addresses = [str(address_info[4][0]) for address_info in address_infos]
        if not all(self._is_public_address(address) for address in host_addresses):
            logger.warning("Refused {}: its host has a non-public address", hop_url)
            raise AppException(
                AppErrorCode.PAGE_URL_NOT_ALLOWED, details=[{"url": str(hop_url)}]
            )

    @staticmethod
    def _is_public_address(address_text: str) -> bool:
        """Tell whether an IP address is reachable on the public internet."""
        address = ipaddress.ip_address(address_text.split("%")[0])
        if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
            address = address.ipv4_mapped
        return address.is_global and not address.is_multicast

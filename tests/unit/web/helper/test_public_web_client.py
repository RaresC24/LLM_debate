import socket
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from arena.config.settings import HttpClientSettings
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.http_client import HttpClient
from arena.web.helper.public_web_client import WEB_MAX_REDIRECTS, PublicWebClient
from tests.unit.web.web_builders import PUBLIC_ADDRESS, build_address_infos

GETADDRINFO_PATH = "arena.web.helper.public_web_client.socket.getaddrinfo"
SLEEP_PATH = "arena.helper.http_client.asyncio.sleep"
LOGGER_PATH = "arena.web.helper.public_web_client.logger"
SOURCE_URL = "https://news.test/article"


def build_public_web_client(
    handler: Callable[[httpx.Request], httpx.Response],
) -> PublicWebClient:
    http_client = HttpClient(
        HttpClientSettings(), transport=httpx.MockTransport(handler)
    )
    return PublicWebClient(http_client)


def build_redirect(location: str) -> httpx.Response:
    return httpx.Response(302, headers={"location": location})


class TestPublicWebClient:
    @pytest.fixture(autouse=True)
    def getaddrinfo_mock(self) -> Iterator[MagicMock]:
        with patch(
            GETADDRINFO_PATH, return_value=build_address_infos(PUBLIC_ADDRESS)
        ) as getaddrinfo_mock:
            yield getaddrinfo_mock

    @pytest.fixture(autouse=True)
    def sleep_mock(self) -> Iterator[AsyncMock]:
        with patch(SLEEP_PATH, new=AsyncMock()) as sleep_mock:
            yield sleep_mock

    @pytest.mark.asyncio
    async def test_fetch_response_returns_the_answer_and_names_the_app(self) -> None:
        sent_requests: list[httpx.Request] = []

        def answer(request: httpx.Request) -> httpx.Response:
            sent_requests.append(request)
            return httpx.Response(200, text="page")

        http_response = await build_public_web_client(answer).fetch_response(SOURCE_URL)

        assert http_response.text == "page"
        assert "debate-arena" in sent_requests[0].headers["User-Agent"]

    @pytest.mark.asyncio
    async def test_fetch_response_follows_redirects_checking_every_hop(self) -> None:
        checked_urls: list[str] = []

        def answer(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/article":
                return build_redirect("/moved")
            if request.url.path == "/moved":
                return build_redirect("https://other.test/final")
            return httpx.Response(200, text="final page")

        @asynccontextmanager
        async def record_url(hop_url: str) -> AsyncIterator[None]:
            checked_urls.append(hop_url)
            yield

        http_response = await build_public_web_client(answer).fetch_response(
            SOURCE_URL, record_url
        )

        assert http_response.text == "final page"
        assert checked_urls == [
            SOURCE_URL,
            "https://news.test/moved",
            "https://other.test/final",
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "source_url",
        [
            "ftp://news.test/file",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "https://news.test:port/x",
            "https://news.test:99999/x",
            "https:///no-host",
            "",
        ],
    )
    async def test_fetch_response_refuses_a_url_that_is_not_a_web_address(
        self, source_url: str
    ) -> None:
        answer_mock = MagicMock(return_value=httpx.Response(200))

        with pytest.raises(AppException) as error:
            await build_public_web_client(answer_mock).fetch_response(source_url)

        assert error.value.error_code is AppErrorCode.PAGE_URL_NOT_ALLOWED
        answer_mock.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "address",
        [
            "127.0.0.1",
            "10.0.0.5",
            "192.168.1.20",
            "169.254.169.254",
            "100.64.0.1",
            "::1",
            "::ffff:127.0.0.1",
            "fd00::1",
            "224.0.0.1",
        ],
    )
    async def test_fetch_response_refuses_a_host_with_a_non_public_address(
        self, getaddrinfo_mock: MagicMock, address: str
    ) -> None:
        getaddrinfo_mock.return_value = build_address_infos(PUBLIC_ADDRESS, address)
        answer_mock = MagicMock(return_value=httpx.Response(200))

        with pytest.raises(AppException) as error:
            await build_public_web_client(answer_mock).fetch_response(SOURCE_URL)

        assert error.value.error_code is AppErrorCode.PAGE_URL_NOT_ALLOWED
        assert error.value.details == [{"url": SOURCE_URL}]
        answer_mock.assert_not_called()

    @pytest.mark.asyncio
    async def test_fetch_response_refuses_a_redirect_to_a_non_public_host(
        self, getaddrinfo_mock: MagicMock
    ) -> None:
        def resolve(host: str, *args: Any, **kwargs: Any) -> list[tuple[Any, ...]]:
            address = "127.0.0.1" if host == "localhost" else PUBLIC_ADDRESS
            return build_address_infos(address)

        getaddrinfo_mock.side_effect = resolve
        client = build_public_web_client(
            lambda request: build_redirect("http://localhost:6333/collections")
        )

        with pytest.raises(AppException) as error:
            await client.fetch_response(SOURCE_URL)

        assert error.value.error_code is AppErrorCode.PAGE_URL_NOT_ALLOWED
        assert error.value.details == [{"url": "http://localhost:6333/collections"}]

    @pytest.mark.asyncio
    async def test_fetch_response_raises_when_it_redirects_too_often(self) -> None:
        answer_mock = MagicMock(return_value=build_redirect("/again"))

        with pytest.raises(AppException) as error:
            await build_public_web_client(answer_mock).fetch_response(SOURCE_URL)

        assert error.value.error_code is AppErrorCode.EXTERNAL_REQUEST_FAILED
        assert answer_mock.call_count == WEB_MAX_REDIRECTS + 1

    @pytest.mark.asyncio
    async def test_fetch_response_raises_when_the_host_cannot_be_resolved(
        self, getaddrinfo_mock: MagicMock
    ) -> None:
        getaddrinfo_mock.side_effect = socket.gaierror("Name or service not known")

        with pytest.raises(AppException) as error:
            await build_public_web_client(
                lambda request: httpx.Response(200)
            ).fetch_response(SOURCE_URL)

        assert error.value.error_code is AppErrorCode.EXTERNAL_SERVICE_UNREACHABLE

    @pytest.mark.asyncio
    async def test_fetch_response_logs_an_unresolved_host_in_one_line(
        self, getaddrinfo_mock: MagicMock
    ) -> None:
        getaddrinfo_mock.side_effect = socket.gaierror("Name or service not known")

        with patch(LOGGER_PATH) as logger_mock, pytest.raises(AppException):
            await build_public_web_client(
                lambda request: httpx.Response(200)
            ).fetch_response(SOURCE_URL)

        (failure_line,) = logger_mock.error.call_args_list
        assert isinstance(failure_line.args[2], socket.gaierror)
        logger_mock.exception.assert_not_called()

    @pytest.mark.asyncio
    async def test_fetch_response_stops_when_the_hop_check_refuses(self) -> None:
        answer_mock = MagicMock(return_value=httpx.Response(200))

        @asynccontextmanager
        async def refuse(hop_url: str) -> AsyncIterator[None]:
            raise AppException(AppErrorCode.PAGE_BLOCKED_BY_ROBOTS)
            yield

        with pytest.raises(AppException) as error:
            await build_public_web_client(answer_mock).fetch_response(
                SOURCE_URL, refuse
            )

        assert error.value.error_code is AppErrorCode.PAGE_BLOCKED_BY_ROBOTS
        answer_mock.assert_not_called()

    @pytest.mark.asyncio
    async def test_fetch_response_raises_when_the_page_answers_an_error(self) -> None:
        client = build_public_web_client(lambda request: httpx.Response(404))

        with pytest.raises(AppException) as error:
            await client.fetch_response(SOURCE_URL)

        assert error.value.error_code is AppErrorCode.EXTERNAL_REQUEST_FAILED

    @pytest.mark.asyncio
    async def test_fetch_response_checks_the_url_as_it_is_sent(self) -> None:
        checked_urls: list[str] = []

        @asynccontextmanager
        async def record_url(hop_url: str) -> AsyncIterator[None]:
            checked_urls.append(hop_url)
            yield

        await build_public_web_client(
            lambda request: httpx.Response(200)
        ).fetch_response("HTTPS://News.TEST/a/./b/../c", record_url)

        assert checked_urls == ["https://news.test/a/c"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("location", ["ftp://news.test/file", "file:///etc/passwd"])
    async def test_fetch_response_refuses_a_redirect_to_another_scheme(
        self, location: str
    ) -> None:
        client = build_public_web_client(lambda request: build_redirect(location))

        with pytest.raises(AppException) as error:
            await client.fetch_response(SOURCE_URL)

        assert error.value.error_code is AppErrorCode.PAGE_URL_NOT_ALLOWED
        assert error.value.details == [{"url": location}]

    @pytest.mark.asyncio
    async def test_fetch_response_raises_when_a_redirect_has_no_location(self) -> None:
        client = build_public_web_client(lambda request: httpx.Response(302))

        with pytest.raises(AppException) as error:
            await client.fetch_response(SOURCE_URL)

        assert error.value.error_code is AppErrorCode.EXTERNAL_REQUEST_FAILED
        assert error.value.details == [
            {"method": "GET", "url": SOURCE_URL, "status_code": 302}
        ]

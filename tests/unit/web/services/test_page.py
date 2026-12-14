from collections.abc import Callable, Iterator
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from arena.config.settings import HttpClientSettings, WebSettings
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.http_client import HttpClient
from arena.web.helper.page_extractor import PageExtractor
from arena.web.helper.public_web_client import PublicWebClient
from arena.web.mapper.web_page_mapper import WebPageMapper
from arena.web.models.page import PageContentType
from arena.web.services.crawl_policy import CRAWL_HOST_MIN_PAUSE_SECONDS, CrawlPolicy
from arena.web.services.page import PageService
from tests.unit.database.fake_database import build_database_mock
from tests.unit.web.web_builders import (
    ARTICLE_SENTENCE,
    PUBLIC_ADDRESS,
    build_address_infos,
    build_html_page,
    build_page,
)

GETADDRINFO_PATH = "arena.web.helper.public_web_client.socket.getaddrinfo"
SLEEP_PATH = "arena.web.services.crawl_policy.asyncio.sleep"
WEB_PAGE_REPOSITORY_PATH = "arena.web.services.page.WebPageRepository"
SOURCE_URL = "https://news.test/nuclear"
FACT_CHECK_URL = "https://www.politifact.com/factchecks/2024/claim/"


def build_page_service(
    handler: Callable[[httpx.Request], httpx.Response],
    is_fact_check_blocklist_enabled: bool = False,
    is_frozen: bool = False,
) -> PageService:
    http_client = HttpClient(
        HttpClientSettings(), transport=httpx.MockTransport(handler)
    )
    public_web_client = PublicWebClient(http_client)
    return PageService(
        WebSettings(
            is_fact_check_blocklist_enabled=is_fact_check_blocklist_enabled,
            is_frozen=is_frozen,
        ),
        public_web_client,
        CrawlPolicy(public_web_client),
        PageExtractor(),
        build_database_mock(),
        WebPageMapper(),
    )


def build_site_answer(
    robots_text: str = "", redirects: dict[str, str] | None = None
) -> tuple[Callable[[httpx.Request], httpx.Response], list[str]]:
    """Answer like a small site: robots.txt, redirects, then an article page."""
    requested_urls: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text=robots_text)
        if redirects and str(request.url) in redirects:
            return httpx.Response(
                302, headers={"location": redirects[str(request.url)]}
            )
        return httpx.Response(
            200, content=build_html_page(), headers={"content-type": "text/html"}
        )

    return answer, requested_urls


class TestPageService:
    @pytest.fixture(autouse=True)
    def web_page_repository_mock(self) -> Iterator[MagicMock]:
        with patch(WEB_PAGE_REPOSITORY_PATH, autospec=True) as repository_class_mock:
            web_page_repository_mock = repository_class_mock.return_value
            web_page_repository_mock.find_by_source_url.return_value = None
            yield web_page_repository_mock

    @pytest.fixture(autouse=True)
    def getaddrinfo_mock(self) -> Iterator[None]:
        with patch(GETADDRINFO_PATH, return_value=build_address_infos(PUBLIC_ADDRESS)):
            yield

    @pytest.fixture(autouse=True)
    def sleep_mock(self) -> Iterator[AsyncMock]:
        with patch(SLEEP_PATH, new=AsyncMock()) as sleep_mock:
            yield sleep_mock

    @pytest.mark.asyncio
    async def test_fetch_page_returns_the_page_text_after_reading_robots(
        self,
    ) -> None:
        answer, requested_urls = build_site_answer()

        page = await build_page_service(answer).fetch_page(SOURCE_URL)

        assert ARTICLE_SENTENCE.strip() in page.text
        assert page.content_type is PageContentType.HTML
        assert requested_urls == ["https://news.test/robots.txt", SOURCE_URL]

    @pytest.mark.asyncio
    async def test_fetch_page_raises_when_robots_disallows_the_page(self) -> None:
        answer, requested_urls = build_site_answer("User-agent: *\nDisallow: /\n")

        with pytest.raises(AppException) as error:
            await build_page_service(answer).fetch_page(SOURCE_URL)

        assert error.value.error_code is AppErrorCode.PAGE_BLOCKED_BY_ROBOTS
        assert error.value.details == [{"url": SOURCE_URL}]
        assert requested_urls == ["https://news.test/robots.txt"]

    @pytest.mark.asyncio
    async def test_fetch_page_checks_robots_of_a_redirect_target(self) -> None:
        answer, requested_urls = build_site_answer(
            "User-agent: *\nDisallow: /blocked\n",
            redirects={SOURCE_URL: "https://news.test/blocked"},
        )

        with pytest.raises(AppException) as error:
            await build_page_service(answer).fetch_page(SOURCE_URL)

        assert error.value.error_code is AppErrorCode.PAGE_BLOCKED_BY_ROBOTS
        assert "https://news.test/blocked" not in requested_urls

    @pytest.mark.asyncio
    async def test_fetch_page_refuses_fact_check_sites_while_blocked(self) -> None:
        answer, requested_urls = build_site_answer()

        with pytest.raises(AppException) as error:
            await build_page_service(
                answer, is_fact_check_blocklist_enabled=True
            ).fetch_page(FACT_CHECK_URL)

        assert error.value.error_code is AppErrorCode.PAGE_URL_NOT_ALLOWED
        assert requested_urls == []

    @pytest.mark.asyncio
    async def test_fetch_page_refuses_a_redirect_to_a_blocked_fact_check_site(
        self,
    ) -> None:
        answer, requested_urls = build_site_answer(
            redirects={SOURCE_URL: FACT_CHECK_URL}
        )

        with pytest.raises(AppException) as error:
            await build_page_service(
                answer, is_fact_check_blocklist_enabled=True
            ).fetch_page(SOURCE_URL)

        assert error.value.error_code is AppErrorCode.PAGE_URL_NOT_ALLOWED
        assert FACT_CHECK_URL not in requested_urls

    @pytest.mark.asyncio
    async def test_fetch_page_fetches_fact_check_sites_by_default(self) -> None:
        answer, _ = build_site_answer()

        page = await build_page_service(answer).fetch_page(FACT_CHECK_URL)

        assert page.source_url == FACT_CHECK_URL

    @pytest.mark.asyncio
    async def test_fetch_page_holds_the_turn_of_every_redirect_host(
        self, sleep_mock: AsyncMock
    ) -> None:
        answer, requested_urls = build_site_answer(
            redirects={SOURCE_URL: "https://other.test/page"}
        )
        page_service = build_page_service(answer)

        await page_service.fetch_page(SOURCE_URL)
        sleep_mock.assert_not_awaited()
        await page_service.fetch_page("https://other.test/second")

        sleep_mock.assert_awaited_once()
        (pause_seconds,) = sleep_mock.await_args_list[0].args
        assert 0 < pause_seconds <= CRAWL_HOST_MIN_PAUSE_SECONDS
        assert "https://other.test/robots.txt" in requested_urls

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("page_response", "error_code"),
        [
            (httpx.Response(404), AppErrorCode.EXTERNAL_REQUEST_FAILED),
            (
                httpx.Response(
                    200, content=b"\x89PNG", headers={"content-type": "image/png"}
                ),
                AppErrorCode.PAGE_CONTENT_UNSUPPORTED,
            ),
        ],
    )
    async def test_fetch_page_raises_when_the_page_cannot_be_read(
        self, page_response: httpx.Response, error_code: AppErrorCode
    ) -> None:
        def answer(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/robots.txt":
                return httpx.Response(404)
            return page_response

        with pytest.raises(AppException) as error:
            await build_page_service(answer).fetch_page(SOURCE_URL)

        assert error.value.error_code is error_code

    @pytest.mark.asyncio
    async def test_fetch_page_caches_the_page_with_the_address_it_was_read_from(
        self, web_page_repository_mock: MagicMock
    ) -> None:
        answer, _ = build_site_answer(redirects={SOURCE_URL: "https://news.test/moved"})

        page = await build_page_service(answer).fetch_page(SOURCE_URL)

        (saved_page,) = web_page_repository_mock.save.await_args.args
        assert saved_page.source_url == SOURCE_URL
        assert saved_page.final_url == "https://news.test/moved"
        assert saved_page.text == page.text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_frozen", [False, True])
    async def test_fetch_page_answers_from_the_web_cache_without_a_request(
        self, web_page_repository_mock: MagicMock, is_frozen: bool
    ) -> None:
        cached_page = build_page(SOURCE_URL)
        web_page_repository_mock.find_by_source_url.return_value = (
            WebPageMapper().build_web_page(cached_page, final_url=SOURCE_URL)
        )
        answer, requested_urls = build_site_answer()

        page = await build_page_service(answer, is_frozen=is_frozen).fetch_page(
            SOURCE_URL
        )

        assert page == cached_page
        assert requested_urls == []
        web_page_repository_mock.save.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_fetch_page_refuses_a_cached_page_read_from_a_blocked_site(
        self, web_page_repository_mock: MagicMock
    ) -> None:
        web_page_repository_mock.find_by_source_url.return_value = (
            WebPageMapper().build_web_page(
                build_page(SOURCE_URL), final_url=FACT_CHECK_URL
            )
        )
        answer, _ = build_site_answer()

        with pytest.raises(AppException) as error:
            await build_page_service(
                answer, is_fact_check_blocklist_enabled=True
            ).fetch_page(SOURCE_URL)

        assert error.value.error_code is AppErrorCode.PAGE_URL_NOT_ALLOWED
        assert error.value.details == [{"url": FACT_CHECK_URL}]

    @pytest.mark.asyncio
    async def test_fetch_page_refuses_a_blocked_site_before_reading_the_cache(
        self, web_page_repository_mock: MagicMock
    ) -> None:
        answer, _ = build_site_answer()

        with pytest.raises(AppException) as error:
            await build_page_service(
                answer, is_fact_check_blocklist_enabled=True
            ).fetch_page(FACT_CHECK_URL)

        assert error.value.error_code is AppErrorCode.PAGE_URL_NOT_ALLOWED
        web_page_repository_mock.find_by_source_url.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_fetch_page_raises_when_frozen_and_not_cached(self) -> None:
        answer, requested_urls = build_site_answer()

        with pytest.raises(AppException) as error:
            await build_page_service(answer, is_frozen=True).fetch_page(SOURCE_URL)

        assert error.value.error_code is AppErrorCode.WEB_CACHE_MISS_IN_FROZEN_MODE
        assert error.value.details == [{"url": SOURCE_URL}]
        assert requested_urls == []

    @pytest.mark.asyncio
    async def test_fetch_page_html_returns_the_markup_after_reading_robots(
        self, web_page_repository_mock: MagicMock
    ) -> None:
        answer, requested_urls = build_site_answer()

        page_html = await build_page_service(answer).fetch_page_html(SOURCE_URL)

        assert page_html == build_html_page().decode()
        assert requested_urls == ["https://news.test/robots.txt", SOURCE_URL]
        web_page_repository_mock.find_by_source_url.assert_not_awaited()
        web_page_repository_mock.save.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_fetch_page_html_raises_when_robots_disallows_the_page(
        self,
    ) -> None:
        answer, _ = build_site_answer(robots_text="User-agent: *\nDisallow: /")

        with pytest.raises(AppException) as error:
            await build_page_service(answer).fetch_page_html(SOURCE_URL)

        assert error.value.error_code is AppErrorCode.PAGE_BLOCKED_BY_ROBOTS

    @pytest.mark.asyncio
    async def test_fetch_page_html_refuses_a_pdf(self) -> None:
        def answer(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/robots.txt":
                return httpx.Response(404)
            return httpx.Response(
                200, content=b"%PDF-1.7", headers={"content-type": "application/pdf"}
            )

        with pytest.raises(AppException) as error:
            await build_page_service(answer).fetch_page_html(SOURCE_URL)

        assert error.value.error_code is AppErrorCode.PAGE_CONTENT_UNSUPPORTED
        assert error.value.details == [{"url": SOURCE_URL}]

    @pytest.mark.asyncio
    async def test_fetch_page_html_refuses_fact_check_sites_while_blocked(
        self,
    ) -> None:
        answer, requested_urls = build_site_answer()

        with pytest.raises(AppException) as error:
            await build_page_service(
                answer, is_fact_check_blocklist_enabled=True
            ).fetch_page_html(FACT_CHECK_URL)

        assert error.value.error_code is AppErrorCode.PAGE_URL_NOT_ALLOWED
        assert requested_urls == []

    @pytest.mark.asyncio
    async def test_fetch_page_html_raises_when_frozen(self) -> None:
        answer, requested_urls = build_site_answer()

        with pytest.raises(AppException) as error:
            await build_page_service(answer, is_frozen=True).fetch_page_html(SOURCE_URL)

        assert error.value.error_code is AppErrorCode.WEB_CACHE_MISS_IN_FROZEN_MODE
        assert requested_urls == []

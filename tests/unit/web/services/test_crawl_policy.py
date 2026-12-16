import asyncio
import itertools
from collections.abc import Iterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.web.helper.public_web_client import PublicWebClient
from arena.web.services.crawl_policy import (
    CRAWL_HOST_MAX_PAUSE_SECONDS,
    CRAWL_HOST_MIN_PAUSE_SECONDS,
    ROBOTS_ACCEPTED_STATUS_CODES,
    CrawlPolicy,
)
from tests.unit.web.web_builders import build_http_response

SLEEP_PATH = "arena.web.services.crawl_policy.asyncio.sleep"
TIME_PATH = "arena.web.services.crawl_policy.time"
ROBOTS_TEXT = "User-agent: *\nDisallow: /private\n"


class TestCrawlPolicy:
    @pytest.fixture
    def public_web_client_mock(self) -> AsyncMock:
        public_web_client_mock = AsyncMock(spec=PublicWebClient)
        public_web_client_mock.fetch_response.return_value = build_http_response(
            content=ROBOTS_TEXT.encode()
        )
        return public_web_client_mock

    @pytest.fixture
    def sleep_mock(self) -> Iterator[AsyncMock]:
        with patch(SLEEP_PATH, new=AsyncMock()) as sleep_mock:
            yield sleep_mock

    @pytest.fixture
    def time_mock(self) -> Iterator[MagicMock]:
        with patch(TIME_PATH) as time_mock:
            time_mock.monotonic.return_value = 100.0
            yield time_mock

    @pytest.mark.asyncio
    async def test_is_fetch_allowed_follows_the_site_rules(
        self, public_web_client_mock: AsyncMock
    ) -> None:
        crawl_policy = CrawlPolicy(public_web_client_mock)

        assert await crawl_policy.is_fetch_allowed("https://a.test/public/page")
        assert not await crawl_policy.is_fetch_allowed("https://a.test/private/page")
        public_web_client_mock.fetch_response.assert_awaited_once_with(
            "https://a.test/robots.txt",
            accepted_status_codes=ROBOTS_ACCEPTED_STATUS_CODES,
        )

    @pytest.mark.asyncio
    async def test_is_fetch_allowed_obeys_rules_for_the_app_agent(
        self, public_web_client_mock: AsyncMock
    ) -> None:
        public_web_client_mock.fetch_response.return_value = build_http_response(
            content=b"User-agent: debate-arena\nDisallow: /\n"
        )

        assert not await CrawlPolicy(public_web_client_mock).is_fetch_allowed(
            "https://a.test/page"
        )

    @pytest.mark.asyncio
    async def test_is_fetch_allowed_downloads_robots_once_per_site(
        self, public_web_client_mock: AsyncMock
    ) -> None:
        crawl_policy = CrawlPolicy(public_web_client_mock)

        await crawl_policy.is_fetch_allowed("https://a.test/one")
        await crawl_policy.is_fetch_allowed("https://A.test/two")
        await crawl_policy.is_fetch_allowed("https://b.test/one")

        assert [
            call.args[0]
            for call in public_web_client_mock.fetch_response.await_args_list
        ] == ["https://a.test/robots.txt", "https://b.test/robots.txt"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("status_code", "is_allowed"),
        [
            (404, True),
            (410, True),
            (401, False),
            (403, False),
            (429, False),
            (503, False),
        ],
    )
    async def test_is_fetch_allowed_reads_a_failed_robots_answer(
        self, public_web_client_mock: AsyncMock, status_code: int, is_allowed: bool
    ) -> None:
        public_web_client_mock.fetch_response.return_value = build_http_response(
            status_code=status_code, content=b"Disallow: /"
        )

        assert (
            await CrawlPolicy(public_web_client_mock).is_fetch_allowed(
                "https://a.test/page"
            )
            is is_allowed
        )

    @pytest.mark.asyncio
    async def test_is_fetch_allowed_raises_when_robots_cannot_be_requested(
        self, public_web_client_mock: AsyncMock
    ) -> None:
        public_web_client_mock.fetch_response.side_effect = AppException(
            AppErrorCode.EXTERNAL_SERVICE_UNREACHABLE
        )

        with pytest.raises(AppException) as error:
            await CrawlPolicy(public_web_client_mock).is_fetch_allowed(
                "https://a.test/page"
            )

        assert error.value.error_code is AppErrorCode.EXTERNAL_SERVICE_UNREACHABLE

    @pytest.mark.asyncio
    async def test_hold_host_turn_pauses_between_requests_to_one_host(
        self,
        public_web_client_mock: AsyncMock,
        sleep_mock: AsyncMock,
        time_mock: MagicMock,
    ) -> None:
        crawl_policy = CrawlPolicy(public_web_client_mock)

        async with crawl_policy.hold_host_turn("https://a.test/one"):
            pass
        async with crawl_policy.hold_host_turn("https://b.test/one"):
            pass
        sleep_mock.assert_not_awaited()
        async with crawl_policy.hold_host_turn("https://a.test/two"):
            pass

        sleep_mock.assert_awaited_once_with(CRAWL_HOST_MIN_PAUSE_SECONDS)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("crawl_delay", "pause_seconds"),
        [("4", 4.0), ("600", CRAWL_HOST_MAX_PAUSE_SECONDS)],
    )
    async def test_hold_host_turn_pauses_for_the_site_crawl_delay_up_to_a_limit(
        self,
        public_web_client_mock: AsyncMock,
        sleep_mock: AsyncMock,
        time_mock: MagicMock,
        crawl_delay: str,
        pause_seconds: float,
    ) -> None:
        public_web_client_mock.fetch_response.return_value = build_http_response(
            content=f"User-agent: *\nCrawl-delay: {crawl_delay}\n".encode()
        )
        crawl_policy = CrawlPolicy(public_web_client_mock)
        await crawl_policy.is_fetch_allowed("https://a.test/one")

        async with crawl_policy.hold_host_turn("https://a.test/one"):
            pass
        async with crawl_policy.hold_host_turn("https://a.test/two"):
            pass

        sleep_mock.assert_awaited_once_with(pause_seconds)

    @pytest.mark.asyncio
    async def test_hold_host_turn_lets_one_request_at_a_time_reach_a_host(
        self, public_web_client_mock: AsyncMock, time_mock: MagicMock
    ) -> None:
        time_mock.monotonic.side_effect = itertools.count(100.0, 100.0)
        crawl_policy = CrawlPolicy(public_web_client_mock)
        turn_events: list[str] = []
        first_turn_started = asyncio.Event()
        first_turn_released = asyncio.Event()

        async def take_first_turn() -> None:
            async with crawl_policy.hold_host_turn("https://a.test/one"):
                turn_events.append("first started")
                first_turn_started.set()
                await first_turn_released.wait()
                turn_events.append("first ended")

        async def take_second_turn() -> None:
            await first_turn_started.wait()
            async with crawl_policy.hold_host_turn("https://a.test/two"):
                turn_events.append("second started")

        first_turn = asyncio.create_task(take_first_turn())
        second_turn = asyncio.create_task(take_second_turn())
        await first_turn_started.wait()
        for _ in range(3):
            await asyncio.sleep(0)
        assert turn_events == ["first started"]
        first_turn_released.set()
        await asyncio.gather(first_turn, second_turn)

        assert turn_events == ["first started", "first ended", "second started"]

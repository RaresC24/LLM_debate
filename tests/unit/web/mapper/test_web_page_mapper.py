from datetime import UTC, datetime, timedelta, timezone

from arena.web.mapper.web_page_mapper import WebPageMapper
from tests.unit.web.web_builders import build_page


class TestWebPageMapper:
    def test_build_web_page_keeps_the_page_and_where_it_was_read(self) -> None:
        web_page = WebPageMapper().build_web_page(
            build_page(), final_url="https://news.test/moved"
        )

        assert web_page.source_url == "https://news.test/nuclear"
        assert web_page.final_url == "https://news.test/moved"
        assert web_page.content_type == "html"

    def test_build_web_page_writes_the_fetch_time_in_utc(self) -> None:
        page = build_page().model_copy(
            update={
                "fetched_at": datetime(
                    2026, 12, 13, 23, 0, tzinfo=timezone(timedelta(hours=2))
                )
            }
        )

        web_page = WebPageMapper().build_web_page(page, final_url=page.source_url)

        assert web_page.fetched_at == datetime(2026, 12, 13, 21, 0, tzinfo=UTC)
        assert web_page.fetched_at.tzinfo is UTC

    def test_build_page_reads_back_the_page_with_a_utc_fetch_time(self) -> None:
        web_page_mapper = WebPageMapper()
        page = build_page()
        web_page = web_page_mapper.build_web_page(page, final_url=page.source_url)
        # SQLite returns times without their time zone.
        web_page.fetched_at = web_page.fetched_at.replace(tzinfo=None)

        assert web_page_mapper.build_page(web_page) == page

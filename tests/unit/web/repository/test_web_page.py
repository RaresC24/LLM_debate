from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.dialects import sqlite
from sqlalchemy.exc import SQLAlchemyError

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.web.repository.web_page import WebPageRepository
from arena.web.schemas.web_page import WebPage
from tests.unit.database.fake_database import build_db_session_mock

SOURCE_URL = "https://news.test/nuclear"


def build_web_page() -> WebPage:
    return WebPage(
        source_url=SOURCE_URL,
        final_url=SOURCE_URL,
        title=None,
        text="Nuclear output rose in 2022.",
        published_on=None,
        content_type="html",
        fetched_at=datetime(2026, 12, 13, 21, 0, tzinfo=UTC),
    )


def compile_sent_statement(db_session_mock: AsyncMock, literal_binds: bool) -> str:
    statement = db_session_mock.execute.await_args.args[0]
    return str(
        statement.compile(
            dialect=sqlite.dialect(), compile_kwargs={"literal_binds": literal_binds}
        )
    )


class TestWebPageRepository:
    @pytest.mark.asyncio
    async def test_find_by_source_url_returns_the_row(self) -> None:
        db_session_mock = build_db_session_mock()
        web_page = build_web_page()
        db_session_mock.execute.return_value.scalar_one_or_none.return_value = web_page

        found_page = await WebPageRepository(db_session_mock).find_by_source_url(
            SOURCE_URL
        )

        assert found_page is web_page
        assert f"WHERE web_pages.source_url = '{SOURCE_URL}'" in (
            compile_sent_statement(db_session_mock, literal_binds=True)
        )

    @pytest.mark.asyncio
    async def test_save_inserts_unless_the_url_is_cached(self) -> None:
        db_session_mock = build_db_session_mock()

        await WebPageRepository(db_session_mock).save(build_web_page())

        sql = compile_sent_statement(db_session_mock, literal_binds=False)
        assert sql.startswith("INSERT INTO web_pages")
        assert "final_url" in sql
        assert sql.endswith("ON CONFLICT (source_url) DO NOTHING")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method_name", ["find", "save"])
    async def test_raises_when_the_query_fails(self, method_name: str) -> None:
        db_session_mock = build_db_session_mock()
        db_session_mock.execute.side_effect = SQLAlchemyError("disk I/O error")
        web_page_repository = WebPageRepository(db_session_mock)

        with pytest.raises(AppException) as error:
            if method_name == "find":
                await web_page_repository.find_by_source_url(SOURCE_URL)
            else:
                await web_page_repository.save(build_web_page())

        assert error.value.error_code is AppErrorCode.DATABASE_QUERY_FAILED

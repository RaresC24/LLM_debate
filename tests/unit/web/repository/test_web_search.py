from unittest.mock import AsyncMock

import pytest
from sqlalchemy.dialects import sqlite
from sqlalchemy.exc import SQLAlchemyError

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.web.repository.web_search import WebSearchRepository
from arena.web.schemas.web_search import WebSearch
from tests.unit.database.fake_database import build_db_session_mock


def build_web_search() -> WebSearch:
    return WebSearch(
        provider_name="duckduckgo",
        query="nuclear energy",
        result_count=5,
        search_results=[{"title": "Title", "rank": 1}],
    )


def compile_sent_statement(db_session_mock: AsyncMock, literal_binds: bool) -> str:
    statement = db_session_mock.execute.await_args.args[0]
    return str(
        statement.compile(
            dialect=sqlite.dialect(), compile_kwargs={"literal_binds": literal_binds}
        )
    )


class TestWebSearchRepository:
    @pytest.mark.asyncio
    async def test_find_by_provider_name_and_query_and_result_count_returns_the_row(
        self,
    ) -> None:
        db_session_mock = build_db_session_mock()
        web_search = build_web_search()
        db_session_mock.execute.return_value.scalar_one_or_none.return_value = (
            web_search
        )

        found_search = await WebSearchRepository(
            db_session_mock
        ).find_by_provider_name_and_query_and_result_count(
            "duckduckgo", "nuclear energy", 5
        )

        assert found_search is web_search
        assert (
            "WHERE web_searches.provider_name = 'duckduckgo' "
            "AND web_searches.\"query\" = 'nuclear energy' "
            "AND web_searches.result_count = 5"
        ) in compile_sent_statement(db_session_mock, literal_binds=True)

    @pytest.mark.asyncio
    async def test_save_inserts_unless_the_search_is_cached(self) -> None:
        db_session_mock = build_db_session_mock()

        await WebSearchRepository(db_session_mock).save(build_web_search())

        sql = compile_sent_statement(db_session_mock, literal_binds=False)
        assert sql.startswith("INSERT INTO web_searches")
        assert sql.endswith(
            'ON CONFLICT (provider_name, "query", result_count) DO NOTHING'
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method_name", ["find", "save"])
    async def test_raises_when_the_query_fails(self, method_name: str) -> None:
        db_session_mock = build_db_session_mock()
        db_session_mock.execute.side_effect = SQLAlchemyError("disk I/O error")
        web_search_repository = WebSearchRepository(db_session_mock)
        find_cached_search = (
            web_search_repository.find_by_provider_name_and_query_and_result_count
        )

        with pytest.raises(AppException) as error:
            if method_name == "find":
                await find_cached_search("duckduckgo", "nuclear energy", 5)
            else:
                await web_search_repository.save(build_web_search())

        assert error.value.error_code is AppErrorCode.DATABASE_QUERY_FAILED

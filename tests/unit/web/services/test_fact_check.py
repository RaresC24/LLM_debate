from collections.abc import Sequence
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.json_lines_file_helper import JsonLinesFileHelper
from arena.web.helper.claim_review_parser import ClaimReviewParser
from arena.web.helper.google_fact_check_client import GoogleFactCheckClient
from arena.web.models.fact_check import FactCheckHarvestSummaryModel, FactCheckModel
from arena.web.services.fact_check import FactCheckService
from arena.web.services.page import PageService
from tests.unit.web.web_builders import build_fact_check

LOGGER_PATH = "arena.web.services.fact_check.logger"
SOURCE_URL = "https://fullfact.org/energy/nuclear-deaths/"
BROKEN_URL = "https://broken.test/fact-check"
PAGE_HTML = "<html>ClaimReview markup</html>"


def build_fact_check_service(
    google_fact_check_client_mock: AsyncMock | None,
    page_service_mock: AsyncMock,
    claim_review_parser_mock: AsyncMock,
    json_lines_file_helper_mock: AsyncMock,
) -> FactCheckService:
    return FactCheckService(
        google_fact_check_client_mock,
        page_service_mock,
        claim_review_parser_mock,
        json_lines_file_helper_mock,
    )


def written_fact_checks(
    json_lines_file_helper_mock: AsyncMock,
) -> Sequence[FactCheckModel]:
    return json_lines_file_helper_mock.write_json_lines.await_args.args[1]


class TestFactCheckService:
    @pytest.fixture
    def fact_check_file(self, tmp_path: Path) -> Path:
        return tmp_path / "factchecks.jsonl"

    @pytest.fixture
    def saved_fact_check_file(self, fact_check_file: Path) -> Path:
        fact_check_file.write_text("", encoding="utf-8")
        return fact_check_file

    @pytest.fixture
    def google_fact_check_client_mock(self) -> AsyncMock:
        return AsyncMock(spec=GoogleFactCheckClient)

    @pytest.fixture
    def page_service_mock(self) -> AsyncMock:
        page_service_mock = AsyncMock(spec=PageService)
        page_service_mock.fetch_page_html.return_value = PAGE_HTML
        return page_service_mock

    @pytest.fixture
    def claim_review_parser_mock(self) -> AsyncMock:
        return AsyncMock(spec=ClaimReviewParser)

    @pytest.fixture
    def json_lines_file_helper_mock(self) -> AsyncMock:
        return AsyncMock(spec=JsonLinesFileHelper)

    @pytest.mark.asyncio
    async def test_harvest_fact_checks_merges_new_fact_checks_into_the_archive(
        self,
        saved_fact_check_file: Path,
        google_fact_check_client_mock: AsyncMock,
        page_service_mock: AsyncMock,
        claim_review_parser_mock: AsyncMock,
        json_lines_file_helper_mock: AsyncMock,
    ) -> None:
        saved_fact_check = build_fact_check("https://a.test/1", "Saved claim")
        refreshed_fact_check = build_fact_check(
            "https://www.a.test/1/", " saved   CLAIM", textual_rating="Mostly false"
        )
        other_claim_on_the_page = build_fact_check("https://a.test/1", "Other claim")
        json_lines_file_helper_mock.read_json_lines.return_value = [
            saved_fact_check,
            build_fact_check("https://b.test/2", "Kept claim"),
        ]
        google_fact_check_client_mock.find_fact_checks.return_value = [
            refreshed_fact_check,
            other_claim_on_the_page,
        ]
        claim_review_parser_mock.find_fact_checks.return_value = [
            build_fact_check(SOURCE_URL, "Page claim")
        ]
        fact_check_service = build_fact_check_service(
            google_fact_check_client_mock,
            page_service_mock,
            claim_review_parser_mock,
            json_lines_file_helper_mock,
        )

        harvest_summary = await fact_check_service.harvest_fact_checks(
            ["nuclear deaths"], [SOURCE_URL], saved_fact_check_file
        )

        assert [
            (fact_check.claim_text, fact_check.textual_rating)
            for fact_check in written_fact_checks(json_lines_file_helper_mock)
        ] == [
            (" saved   CLAIM", "Mostly false"),
            ("Kept claim", "False"),
            ("Other claim", "False"),
            ("Page claim", "False"),
        ]
        json_lines_file_helper_mock.read_json_lines.assert_awaited_once_with(
            saved_fact_check_file, FactCheckModel
        )
        google_fact_check_client_mock.find_fact_checks.assert_awaited_once_with(
            "nuclear deaths"
        )
        claim_review_parser_mock.find_fact_checks.assert_awaited_once_with(
            SOURCE_URL, PAGE_HTML
        )
        assert harvest_summary == FactCheckHarvestSummaryModel(
            fact_check_file=saved_fact_check_file,
            query_count=1,
            source_url_count=1,
            failed_page_count=0,
            found_count=3,
            fact_check_count=4,
        )

    @pytest.mark.asyncio
    async def test_harvest_fact_checks_starts_the_archive_when_it_is_missing(
        self,
        fact_check_file: Path,
        page_service_mock: AsyncMock,
        claim_review_parser_mock: AsyncMock,
        json_lines_file_helper_mock: AsyncMock,
    ) -> None:
        claim_review_parser_mock.find_fact_checks.return_value = [build_fact_check()]
        fact_check_service = build_fact_check_service(
            None,
            page_service_mock,
            claim_review_parser_mock,
            json_lines_file_helper_mock,
        )

        harvest_summary = await fact_check_service.harvest_fact_checks(
            [], [SOURCE_URL], fact_check_file
        )

        json_lines_file_helper_mock.read_json_lines.assert_not_awaited()
        assert written_fact_checks(json_lines_file_helper_mock) == [build_fact_check()]
        assert harvest_summary.fact_check_count == 1

    @pytest.mark.asyncio
    async def test_harvest_fact_checks_skips_counts_and_logs_pages_that_fail(
        self,
        fact_check_file: Path,
        page_service_mock: AsyncMock,
        claim_review_parser_mock: AsyncMock,
        json_lines_file_helper_mock: AsyncMock,
    ) -> None:
        page_service_mock.fetch_page_html.side_effect = [
            AppException(AppErrorCode.PAGE_BLOCKED_BY_ROBOTS),
            PAGE_HTML,
        ]
        claim_review_parser_mock.find_fact_checks.return_value = [build_fact_check()]
        fact_check_service = build_fact_check_service(
            None,
            page_service_mock,
            claim_review_parser_mock,
            json_lines_file_helper_mock,
        )

        with patch(LOGGER_PATH) as logger_mock:
            harvest_summary = await fact_check_service.harvest_fact_checks(
                [], [BROKEN_URL, SOURCE_URL], fact_check_file
            )

        claim_review_parser_mock.find_fact_checks.assert_awaited_once_with(
            SOURCE_URL, PAGE_HTML
        )
        assert harvest_summary.failed_page_count == 1
        assert harvest_summary.found_count == 1
        skip_lines = [call.args[1:] for call in logger_mock.warning.call_args_list]
        assert (BROKEN_URL, "PAGE_BLOCKED_BY_ROBOTS") in skip_lines
        logger_mock.exception.assert_not_called()

    @pytest.mark.asyncio
    async def test_harvest_fact_checks_raises_when_queries_have_no_api_key(
        self,
        fact_check_file: Path,
        page_service_mock: AsyncMock,
        claim_review_parser_mock: AsyncMock,
        json_lines_file_helper_mock: AsyncMock,
    ) -> None:
        fact_check_service = build_fact_check_service(
            None,
            page_service_mock,
            claim_review_parser_mock,
            json_lines_file_helper_mock,
        )

        with pytest.raises(AppException) as error:
            await fact_check_service.harvest_fact_checks(
                ["nuclear deaths"], [], fact_check_file
            )

        assert error.value.error_code is AppErrorCode.FACT_CHECK_API_NOT_CONFIGURED
        page_service_mock.fetch_page_html.assert_not_awaited()
        json_lines_file_helper_mock.write_json_lines.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_harvest_fact_checks_leaves_the_archive_when_a_search_fails(
        self,
        fact_check_file: Path,
        google_fact_check_client_mock: AsyncMock,
        page_service_mock: AsyncMock,
        claim_review_parser_mock: AsyncMock,
        json_lines_file_helper_mock: AsyncMock,
    ) -> None:
        google_fact_check_client_mock.find_fact_checks.side_effect = AppException(
            AppErrorCode.FACT_CHECK_API_REQUEST_FAILED
        )
        fact_check_service = build_fact_check_service(
            google_fact_check_client_mock,
            page_service_mock,
            claim_review_parser_mock,
            json_lines_file_helper_mock,
        )

        with pytest.raises(AppException) as error:
            await fact_check_service.harvest_fact_checks(
                ["nuclear deaths"], [], fact_check_file
            )

        assert error.value.error_code is AppErrorCode.FACT_CHECK_API_REQUEST_FAILED
        json_lines_file_helper_mock.write_json_lines.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_harvest_fact_checks_raises_offline_when_the_archive_is_broken(
        self,
        saved_fact_check_file: Path,
        google_fact_check_client_mock: AsyncMock,
        page_service_mock: AsyncMock,
        claim_review_parser_mock: AsyncMock,
        json_lines_file_helper_mock: AsyncMock,
    ) -> None:
        json_lines_file_helper_mock.read_json_lines.side_effect = AppException(
            AppErrorCode.DATA_FILE_UNREADABLE
        )
        fact_check_service = build_fact_check_service(
            google_fact_check_client_mock,
            page_service_mock,
            claim_review_parser_mock,
            json_lines_file_helper_mock,
        )

        with pytest.raises(AppException) as error:
            await fact_check_service.harvest_fact_checks(
                ["nuclear deaths"], [SOURCE_URL], saved_fact_check_file
            )

        assert error.value.error_code is AppErrorCode.DATA_FILE_UNREADABLE
        google_fact_check_client_mock.find_fact_checks.assert_not_awaited()
        page_service_mock.fetch_page_html.assert_not_awaited()
        json_lines_file_helper_mock.write_json_lines.assert_not_awaited()

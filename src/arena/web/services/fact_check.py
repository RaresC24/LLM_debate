import asyncio
from collections.abc import Sequence
from pathlib import Path

from arena.config.logging import get_logger
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.json_lines_file_helper import JsonLinesFileHelper
from arena.web.helper.claim_review_parser import ClaimReviewParser
from arena.web.helper.google_fact_check_client import GoogleFactCheckClient
from arena.web.helper.source_url_helper import SourceUrlHelper
from arena.web.models.fact_check import FactCheckHarvestSummaryModel, FactCheckModel
from arena.web.services.page import PageService

logger = get_logger(__name__)


class FactCheckService:
    """
    Harvests fact checks into the fact-check archive, a JSON-lines file the
    evidence store ingests: from the Google Fact Check Tools API, and from the
    ClaimReview markup of fact-check pages. Stateless.
    """

    def __init__(
        self,
        google_fact_check_client: GoogleFactCheckClient | None,
        page_service: PageService,
        claim_review_parser: ClaimReviewParser,
        json_lines_file_helper: JsonLinesFileHelper,
    ) -> None:
        """
        :param google_fact_check_client: Client of the Fact Check API; None when
            the settings have no key for it
        :param page_service: Downloads the fact-check pages
        :param claim_review_parser: Reads the fact checks of a page's markup
        :param json_lines_file_helper: Reads and writes the fact-check archive
        """
        self._google_fact_check_client = google_fact_check_client
        self._page_service = page_service
        self._claim_review_parser = claim_review_parser
        self._json_lines_file_helper = json_lines_file_helper

    async def harvest_fact_checks(
        self, queries: Sequence[str], source_urls: Sequence[str], fact_check_file: Path
    ) -> FactCheckHarvestSummaryModel:
        """
        Find fact checks for queries and on pages, and merge them into the archive.

        The archive is read before anything is asked online, so a broken file fails
        the run at once. Fact checks are merged by review URL and claim: one found
        again replaces the saved one in its place, and new ones are appended. A page
        that can't be read is logged, counted and skipped; a failed API search
        fails the run, leaving the archive as it was.

        :param queries: What to ask the Fact Check API; may be empty
        :param source_urls: Fact-check pages whose ClaimReview markup to read; may
            be empty
        :param fact_check_file: The archive; created when missing
        :return: What was found and how many fact checks the archive holds now
        :raises AppException: DATA_FILE_UNREADABLE when the archive can't be read;
            FACT_CHECK_API_NOT_CONFIGURED when queries are given and the settings
            have no key; FACT_CHECK_API_REQUEST_FAILED when a search fails;
            DATA_FILE_WRITE_FAILED when the archive can't be written
        """
        saved_fact_checks = await self._list_saved_fact_checks(fact_check_file)
        api_fact_checks = await self._list_api_fact_checks(queries)
        page_fact_checks, failed_page_count = await self._list_page_fact_checks(
            source_urls
        )
        found_fact_checks = [*api_fact_checks, *page_fact_checks]
        merged_fact_checks = self._merge_fact_checks(
            saved_fact_checks, found_fact_checks
        )
        await self._json_lines_file_helper.write_json_lines(
            fact_check_file, merged_fact_checks
        )
        return FactCheckHarvestSummaryModel(
            fact_check_file=fact_check_file,
            query_count=len(queries),
            source_url_count=len(source_urls),
            failed_page_count=failed_page_count,
            found_count=len(found_fact_checks),
            fact_check_count=len(merged_fact_checks),
        )

    async def _list_saved_fact_checks(
        self, fact_check_file: Path
    ) -> list[FactCheckModel]:
        """
        Read the archive; empty when it doesn't exist yet.

        :raises AppException: DATA_FILE_UNREADABLE when it can't be read
        """
        if not await asyncio.to_thread(fact_check_file.exists):
            return []
        return await self._json_lines_file_helper.read_json_lines(
            fact_check_file, FactCheckModel
        )

    async def _list_api_fact_checks(
        self, queries: Sequence[str]
    ) -> list[FactCheckModel]:
        """
        Search the Fact Check API for each query, one after the other.

        :raises AppException: FACT_CHECK_API_NOT_CONFIGURED when there are queries
            and no key; FACT_CHECK_API_REQUEST_FAILED when a search fails
        """
        if not queries:
            return []
        google_fact_check_client = self._find_google_fact_check_client()
        api_fact_checks: list[FactCheckModel] = []
        for query in queries:
            api_fact_checks.extend(
                await google_fact_check_client.find_fact_checks(query)
            )
        return api_fact_checks

    def _find_google_fact_check_client(self) -> GoogleFactCheckClient:
        """
        Return the Fact Check API's client.

        :raises AppException: FACT_CHECK_API_NOT_CONFIGURED when the settings have
            no key for it
        """
        if self._google_fact_check_client is None:
            logger.warning("The Fact Check API has no key in the settings")
            raise AppException(AppErrorCode.FACT_CHECK_API_NOT_CONFIGURED)
        return self._google_fact_check_client

    async def _list_page_fact_checks(
        self, source_urls: Sequence[str]
    ) -> tuple[list[FactCheckModel], int]:
        """
        Read the ClaimReview markup of each page, one after the other.

        :return: The fact checks found, and how many pages couldn't be read
        """
        page_fact_checks: list[FactCheckModel] = []
        failed_page_count = 0
        for source_url in source_urls:
            try:
                page_html = await self._page_service.fetch_page_html(source_url)
            except AppException as error:
                # The cause was logged where it was raised.
                logger.warning(
                    "Skipped {}: fetching the page failed with {}",
                    source_url,
                    error.error_code.name,
                )
                failed_page_count += 1
                continue
            page_fact_checks.extend(
                await self._claim_review_parser.find_fact_checks(source_url, page_html)
            )
        return page_fact_checks, failed_page_count

    @classmethod
    def _merge_fact_checks(
        cls,
        saved_fact_checks: Sequence[FactCheckModel],
        found_fact_checks: Sequence[FactCheckModel],
    ) -> list[FactCheckModel]:
        """Merge by review URL and claim; a later fact check replaces an earlier."""
        merged_fact_checks: dict[tuple[str, str], FactCheckModel] = {}
        for fact_check in [*saved_fact_checks, *found_fact_checks]:
            merged_fact_checks[cls._build_dedupe_key(fact_check)] = fact_check
        return list(merged_fact_checks.values())

    @staticmethod
    def _build_dedupe_key(fact_check: FactCheckModel) -> tuple[str, str]:
        """Build the key two copies of one fact check share: its page and claim."""
        return (
            SourceUrlHelper.build_dedupe_key(fact_check.review_url),
            " ".join(fact_check.claim_text.casefold().split()),
        )

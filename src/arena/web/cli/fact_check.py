from argparse import ArgumentParser, Namespace
from pathlib import Path

from arena.app_context import AppContext
from arena.cli.command import Command
from arena.config.logging import get_logger

logger = get_logger(__name__)

FACT_CHECK_FILE = Path("data/factchecks.jsonl")


class HarvestFactChecksCommand(Command):
    """`harvest-fact-checks`: add published fact checks to the fact-check archive."""

    @property
    def name(self) -> str:
        """Name typed on the command line."""
        return "harvest-fact-checks"

    @property
    def help_text(self) -> str:
        """One line telling the user what the command does."""
        return (
            f"Find published fact checks through the Google Fact Check Tools API or "
            f"on fact-check pages, and merge them into {FACT_CHECK_FILE.as_posix()} "
            f"(calls the API or downloads the pages)"
        )

    def add_arguments(self, argument_parser: ArgumentParser) -> None:
        """
        Declare the queries or the pages to harvest; a run takes one kind.

        :param argument_parser: The command's parser
        """
        harvest_source_group = argument_parser.add_mutually_exclusive_group(
            required=True
        )
        harvest_source_group.add_argument(
            "--query",
            dest="queries",
            action="append",
            default=[],
            metavar="TEXT",
            help="What to ask the Fact Check API; repeat for several. Needs "
            "WEB__FACT_CHECK_API_KEY",
        )
        harvest_source_group.add_argument(
            "--source-url",
            dest="source_urls",
            action="append",
            default=[],
            metavar="URL",
            help="Fact-check page whose ClaimReview markup to read; repeat for several",
        )

    async def execute(self, app_context: AppContext, arguments: Namespace) -> None:
        """
        Harvest the fact checks and log what was found.

        :param app_context: Open context whose fact-check service is called
        :param arguments: The queries or the pages
        :raises AppException: DATA_FILE_UNREADABLE when the archive can't be read;
            FACT_CHECK_API_NOT_CONFIGURED when there are queries and no key;
            FACT_CHECK_API_REQUEST_FAILED when a search fails;
            DATA_FILE_WRITE_FAILED when the archive can't be written
        """
        harvest_summary = (
            await app_context.build_fact_check_service().harvest_fact_checks(
                arguments.queries, arguments.source_urls, FACT_CHECK_FILE
            )
        )
        logger.info(
            "Harvest found {} fact checks from {} queries and {} pages ({} failed); "
            "{} now holds {}",
            harvest_summary.found_count,
            harvest_summary.query_count,
            harvest_summary.source_url_count,
            harvest_summary.failed_page_count,
            harvest_summary.fact_check_file,
            harvest_summary.fact_check_count,
        )

from argparse import ArgumentParser, Namespace
from pathlib import Path

from arena.app_context import AppContext
from arena.cli.command import Command
from arena.config.logging import get_logger
from arena.constants.motion_constants import G5_COVERAGE_FILE

logger = get_logger(__name__)

RESEARCH_COVERAGE_FILE = Path("data/research/research_coverage.jsonl")


class MeasureResearchCoverageCommand(Command):
    """`measure-research-coverage`: golden set G5's metric over the evidence store."""

    @property
    def name(self) -> str:
        """Name typed on the command line."""
        return "measure-research-coverage"

    @property
    def help_text(self) -> str:
        """One line telling the user what the command does."""
        return (
            "Measure how many key points of golden set G5 the ingested research "
            "evidence covers, and write each key point's result to "
            f"{RESEARCH_COVERAGE_FILE.as_posix()} (searches the evidence store and "
            "asks the model server)"
        )

    def add_arguments(self, argument_parser: ArgumentParser) -> None:
        """
        Declare the output file.

        :param argument_parser: The command's parser
        """
        argument_parser.add_argument(
            "--output-file",
            dest="coverage_file",
            type=Path,
            default=RESEARCH_COVERAGE_FILE,
            metavar="PATH",
            help="JSON-lines file to write. Default: "
            f"{RESEARCH_COVERAGE_FILE.as_posix()}",
        )

    async def execute(self, app_context: AppContext, arguments: Namespace) -> None:
        """
        Measure the coverage and log its totals per side.

        :param app_context: Open context whose coverage service is called
        :param arguments: The output file
        :raises AppException: DATA_FILE_UNREADABLE when G5 can't be read;
            RESEARCH_COVERAGE_EVIDENCE_NOT_FOUND when no G5 motion has evidence in
            the store; LLM_OUTPUT_INVALID when the model gives no valid answer;
            EXTERNAL_SERVICE_UNREACHABLE or EXTERNAL_REQUEST_FAILED when the model
            server can't answer; DATA_FILE_WRITE_FAILED when the file can't be
            written
        """
        research_coverage_service = app_context.build_research_coverage_service()
        coverage_summary = await research_coverage_service.measure_research_coverage(
            G5_COVERAGE_FILE, arguments.coverage_file
        )
        logger.info(
            "Research covers {:.0%} of the key points (G5 motions measured: {}, "
            "skipped without evidence: {}): {} of {} PRO and {} of {} CON; written "
            "to {}",
            coverage_summary.covered_share,
            coverage_summary.motion_count,
            coverage_summary.skipped_motion_count,
            coverage_summary.pro_covered_count,
            coverage_summary.pro_key_point_count,
            coverage_summary.con_covered_count,
            coverage_summary.con_key_point_count,
            coverage_summary.coverage_file,
        )

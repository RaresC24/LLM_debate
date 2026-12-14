from argparse import ArgumentParser, Namespace
from pathlib import Path

from arena.app_context import AppContext
from arena.cli.command import Command
from arena.config.logging import get_logger
from arena.models.motion import MotionModel
from arena.web.models.search import SearchProviderName

logger = get_logger(__name__)


class ResearchCommand(Command):
    """`research`: collect PRO and CON evidence on a motion before a debate."""

    @property
    def name(self) -> str:
        """Name typed on the command line."""
        return "research"

    @property
    def help_text(self) -> str:
        """One line telling the user what the command does."""
        return (
            "Search the web for PRO and CON evidence on a motion and write it to "
            "data/research/<motion-slug>.jsonl (asks the model server and searches "
            "the web)"
        )

    def add_arguments(self, argument_parser: ArgumentParser) -> None:
        """
        Declare the motion, the search providers and the output file.

        :param argument_parser: The command's parser
        """
        argument_parser.add_argument(
            "--motion",
            dest="motion_model",
            type=MotionModel.build_from_motion_text,
            required=True,
            metavar="TEXT",
            help="The motion, in quotes",
        )
        argument_parser.add_argument(
            "--search-provider",
            dest="search_provider_names",
            type=SearchProviderName,
            choices=list(SearchProviderName),
            action="append",
            default=[],
            help="Search provider to ask; repeat for several. Default: "
            "WEB__SEARCH_PROVIDER_NAMES",
        )
        argument_parser.add_argument(
            "--output-file",
            dest="research_file",
            type=Path,
            default=None,
            metavar="PATH",
            help="JSON-lines file to write. Default: data/research/<motion-slug>.jsonl",
        )

    async def execute(self, app_context: AppContext, arguments: Namespace) -> None:
        """
        Research the motion and log what was found.

        :param app_context: Open context whose research service is called
        :param arguments: The motion, search providers and output file
        :raises AppException: LLM_OUTPUT_INVALID when the model writes no valid
            queries; EXTERNAL_SERVICE_UNREACHABLE or EXTERNAL_REQUEST_FAILED when
            the model server can't answer; RESEARCH_EVIDENCE_NOT_FOUND when no page
            could be read; RESEARCH_FILE_WRITE_FAILED when the file can't be written
        """
        research_summary = (
            await app_context.build_research_service().collect_research_evidence(
                arguments.motion_model,
                arguments.search_provider_names,
                arguments.research_file,
            )
        )
        logger.info(
            "Research of motion {} wrote {} pages to {}: {} queries ({} failed), "
            "{} pages found ({} failed, {} duplicate texts)",
            research_summary.motion_id,
            research_summary.evidence_count,
            research_summary.research_file,
            research_summary.query_count,
            research_summary.failed_search_count,
            research_summary.page_count,
            research_summary.failed_page_count,
            research_summary.duplicate_text_count,
        )

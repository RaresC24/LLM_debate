from argparse import ArgumentParser, Namespace
from pathlib import Path

from arena.app_context import AppContext
from arena.cli.command import Command
from arena.config.logging import get_logger
from arena.constants.motion_constants import G5_COVERAGE_FILE

logger = get_logger(__name__)

ARGKP_DIRECTORY = Path("data/raw/argkp")
CLAIM_STANCE_FILES = (
    Path("data/raw/claim_stance/train.csv"),
    Path("data/raw/claim_stance/test.csv"),
)
MOTION_FILE = Path("data/motions.jsonl")


class LoadMotionsCommand(Command):
    """`load-motions`: build the motion list and golden set G5 from the datasets."""

    @property
    def name(self) -> str:
        """Name typed on the command line."""
        return "load-motions"

    @property
    def help_text(self) -> str:
        """One line telling the user what the command does."""
        return (
            f"Read the downloaded ArgKP-2021 and Claim Stance datasets and write the "
            f"motions to {MOTION_FILE.as_posix()} and golden set G5 to "
            f"{G5_COVERAGE_FILE.as_posix()} (local files only)"
        )

    def add_arguments(self, argument_parser: ArgumentParser) -> None:
        """
        Declare where the downloaded datasets are.

        :param argument_parser: The command's parser
        """
        argument_parser.add_argument(
            "--argkp-directory",
            type=Path,
            default=ARGKP_DIRECTORY,
            metavar="PATH",
            help="Folder holding ArgKP-2021's key_points_*.csv files. Default: "
            f"{ARGKP_DIRECTORY.as_posix()}",
        )
        argument_parser.add_argument(
            "--claim-stance-files",
            type=Path,
            nargs="+",
            default=list(CLAIM_STANCE_FILES),
            metavar="PATH",
            help="Claim Stance's CSV files, one per split. Default: "
            + " ".join(
                claim_stance_file.as_posix() for claim_stance_file in CLAIM_STANCE_FILES
            ),
        )

    async def execute(self, app_context: AppContext, arguments: Namespace) -> None:
        """
        Load the motions and log what was written.

        :param app_context: Open context whose motion service is called
        :param arguments: Where the datasets are
        :raises AppException: MOTION_DATASET_INVALID when a dataset file is
            missing, can't be read or has the wrong shape; DATA_FILE_WRITE_FAILED
            when an output file can't be written
        """
        load_summary = await app_context.build_motion_service().load_motions(
            arguments.argkp_directory,
            arguments.claim_stance_files,
            MOTION_FILE,
            G5_COVERAGE_FILE,
        )
        logger.info(
            "Wrote {} ArgKP and {} Claim Stance motions ({} dev) to {}, and {} key "
            "points to {}",
            load_summary.argkp_motion_count,
            load_summary.claim_stance_motion_count,
            load_summary.dev_motion_count,
            load_summary.motion_file,
            load_summary.key_point_count,
            load_summary.key_point_file,
        )

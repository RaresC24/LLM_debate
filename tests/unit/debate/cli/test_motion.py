from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from arena.debate.cli.motion import LoadMotionsCommand
from arena.debate.models.motion import MotionLoadSummaryModel
from arena.debate.services.motion import MotionService


def build_argument_parser() -> ArgumentParser:
    argument_parser = ArgumentParser()
    LoadMotionsCommand().add_arguments(argument_parser)
    return argument_parser


class TestLoadMotionsCommand:
    def test_add_arguments_defaults_to_the_download_folders(self) -> None:
        arguments = build_argument_parser().parse_args([])

        assert arguments.argkp_directory == Path("data/raw/argkp")
        assert arguments.claim_stance_files == [
            Path("data/raw/claim_stance/train.csv"),
            Path("data/raw/claim_stance/test.csv"),
        ]

    def test_add_arguments_reads_other_dataset_paths(self) -> None:
        arguments = build_argument_parser().parse_args(
            ["--argkp-directory", "kpa", "--claim-stance-files", "cs.csv"]
        )

        assert arguments.argkp_directory == Path("kpa")
        assert arguments.claim_stance_files == [Path("cs.csv")]

    @pytest.mark.asyncio
    async def test_execute_writes_the_motion_and_g5_files(self) -> None:
        motion_service_mock = AsyncMock(spec=MotionService)
        motion_service_mock.load_motions.return_value = MotionLoadSummaryModel(
            motion_file=Path("data/motions.jsonl"),
            key_point_file=Path("data/golden/g5_coverage.jsonl"),
            argkp_motion_count=31,
            claim_stance_motion_count=55,
            dev_motion_count=5,
            key_point_count=240,
        )
        app_context_mock = MagicMock()
        app_context_mock.build_motion_service.return_value = motion_service_mock
        arguments = build_argument_parser().parse_args([])

        await LoadMotionsCommand().execute(app_context_mock, arguments)

        motion_service_mock.load_motions.assert_awaited_once_with(
            Path("data/raw/argkp"),
            [
                Path("data/raw/claim_stance/train.csv"),
                Path("data/raw/claim_stance/test.csv"),
            ],
            Path("data/motions.jsonl"),
            Path("data/golden/g5_coverage.jsonl"),
        )

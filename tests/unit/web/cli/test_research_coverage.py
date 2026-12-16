from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from arena.constants.motion_constants import G5_COVERAGE_FILE
from arena.web.cli.research_coverage import (
    RESEARCH_COVERAGE_FILE,
    MeasureResearchCoverageCommand,
)
from arena.web.models.research_coverage import ResearchCoverageSummaryModel
from arena.web.services.research_coverage import ResearchCoverageService

LOGGER_PATH = "arena.web.cli.research_coverage.logger"


def build_argument_parser() -> ArgumentParser:
    argument_parser = ArgumentParser()
    MeasureResearchCoverageCommand().add_arguments(argument_parser)
    return argument_parser


class TestMeasureResearchCoverageCommand:
    def test_name_is_measure_research_coverage(self) -> None:
        assert MeasureResearchCoverageCommand().name == "measure-research-coverage"

    def test_add_arguments_defaults_to_the_research_coverage_file(self) -> None:
        arguments = build_argument_parser().parse_args([])

        assert arguments.coverage_file == RESEARCH_COVERAGE_FILE

    def test_add_arguments_reads_the_output_file(self) -> None:
        arguments = build_argument_parser().parse_args(
            ["--output-file", "out/coverage.jsonl"]
        )

        assert arguments.coverage_file == Path("out/coverage.jsonl")

    @pytest.mark.asyncio
    async def test_execute_measures_the_coverage_and_logs_the_summary_once(
        self,
    ) -> None:
        research_coverage_service_mock = AsyncMock(spec=ResearchCoverageService)
        research_coverage_service_mock.measure_research_coverage.return_value = (
            ResearchCoverageSummaryModel(
                coverage_file=Path("out/coverage.jsonl"),
                motion_count=2,
                skipped_motion_count=1,
                pro_key_point_count=4,
                pro_covered_count=3,
                con_key_point_count=4,
                con_covered_count=1,
            )
        )
        app_context_mock = MagicMock()
        app_context_mock.build_research_coverage_service.return_value = (
            research_coverage_service_mock
        )
        arguments = build_argument_parser().parse_args(
            ["--output-file", "out/coverage.jsonl"]
        )

        with patch(LOGGER_PATH) as logger_mock:
            await MeasureResearchCoverageCommand().execute(app_context_mock, arguments)

        research_coverage_service_mock.measure_research_coverage.assert_awaited_once_with(
            G5_COVERAGE_FILE, Path("out/coverage.jsonl")
        )
        logger_mock.info.assert_called_once()
        assert logger_mock.info.call_args.args[1:] == (
            0.5,
            2,
            1,
            3,
            4,
            1,
            4,
            Path("out/coverage.jsonl"),
        )

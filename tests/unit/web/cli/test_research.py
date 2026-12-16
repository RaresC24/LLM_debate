from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from arena.models.motion import MotionModel
from arena.web.cli.research import ResearchCommand
from arena.web.models.research import ResearchSummaryModel
from arena.web.models.search import SearchProviderName
from arena.web.services.research import ResearchService

MOTION_TEXT = "This house would ban nuclear power"


def build_argument_parser() -> ArgumentParser:
    argument_parser = ArgumentParser()
    ResearchCommand().add_arguments(argument_parser)
    return argument_parser


class TestResearchCommand:
    def test_add_arguments_reads_the_motion_providers_and_output_file(self) -> None:
        arguments = build_argument_parser().parse_args(
            [
                "--motion",
                f" {MOTION_TEXT} ",
                "--search-provider",
                "wikipedia",
                "--search-provider",
                "duckduckgo",
                "--output-file",
                "out/research.jsonl",
            ]
        )

        assert arguments.motion_model == MotionModel.build_from_motion_text(MOTION_TEXT)
        assert arguments.search_provider_names == [
            SearchProviderName.WIKIPEDIA,
            SearchProviderName.DUCKDUCKGO,
        ]
        assert arguments.research_file == Path("out/research.jsonl")

    def test_add_arguments_defaults_to_the_configured_providers_and_file(self) -> None:
        arguments = build_argument_parser().parse_args(["--motion", MOTION_TEXT])

        assert arguments.search_provider_names == []
        assert arguments.research_file is None

    @pytest.mark.parametrize(
        "command_line",
        [
            [],
            ["--motion", "   "],
            ["--motion", MOTION_TEXT, "--search-provider", "altavista"],
        ],
    )
    def test_add_arguments_rejects_a_missing_or_blank_motion_or_unknown_provider(
        self, command_line: list[str]
    ) -> None:
        with pytest.raises(SystemExit):
            build_argument_parser().parse_args(command_line)

    @pytest.mark.asyncio
    async def test_execute_researches_the_motion(self) -> None:
        motion_model = MotionModel.build_from_motion_text(MOTION_TEXT)
        research_service_mock = AsyncMock(spec=ResearchService)
        research_service_mock.collect_research_evidence.return_value = (
            ResearchSummaryModel(
                motion_id=motion_model.motion_id,
                research_file=Path("data/research/motion.jsonl"),
                query_count=6,
                failed_search_count=0,
                page_count=20,
                failed_page_count=3,
                duplicate_text_count=1,
                evidence_count=16,
            )
        )
        app_context_mock = MagicMock()
        app_context_mock.build_research_service.return_value = research_service_mock
        arguments = build_argument_parser().parse_args(["--motion", MOTION_TEXT])

        await ResearchCommand().execute(app_context_mock, arguments)

        research_service_mock.collect_research_evidence.assert_awaited_once_with(
            motion_model, [], None
        )

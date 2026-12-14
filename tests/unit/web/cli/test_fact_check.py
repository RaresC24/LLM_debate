from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from arena.web.cli.fact_check import FACT_CHECK_FILE, HarvestFactChecksCommand
from arena.web.models.fact_check import FactCheckHarvestSummaryModel
from arena.web.services.fact_check import FactCheckService

SOURCE_URL = "https://fullfact.org/energy/nuclear-deaths/"


def build_argument_parser() -> ArgumentParser:
    argument_parser = ArgumentParser()
    HarvestFactChecksCommand().add_arguments(argument_parser)
    return argument_parser


class TestHarvestFactChecksCommand:
    def test_add_arguments_reads_several_queries(self) -> None:
        arguments = build_argument_parser().parse_args(
            ["--query", "nuclear deaths", "--query", "reactor waste"]
        )

        assert arguments.queries == ["nuclear deaths", "reactor waste"]
        assert arguments.source_urls == []

    def test_add_arguments_reads_several_source_urls(self) -> None:
        arguments = build_argument_parser().parse_args(
            ["--source-url", SOURCE_URL, "--source-url", "https://snopes.com/x"]
        )

        assert arguments.source_urls == [SOURCE_URL, "https://snopes.com/x"]
        assert arguments.queries == []

    @pytest.mark.parametrize(
        "command_line",
        [[], ["--query", "nuclear deaths", "--source-url", SOURCE_URL]],
    )
    def test_add_arguments_takes_queries_or_source_urls(
        self, command_line: list[str]
    ) -> None:
        with pytest.raises(SystemExit):
            build_argument_parser().parse_args(command_line)

    @pytest.mark.asyncio
    async def test_execute_harvests_into_the_fact_check_file(self) -> None:
        fact_check_service_mock = AsyncMock(spec=FactCheckService)
        fact_check_service_mock.harvest_fact_checks.return_value = (
            FactCheckHarvestSummaryModel(
                fact_check_file=FACT_CHECK_FILE,
                query_count=1,
                source_url_count=0,
                failed_page_count=0,
                found_count=12,
                fact_check_count=40,
            )
        )
        app_context_mock = MagicMock()
        app_context_mock.build_fact_check_service.return_value = fact_check_service_mock
        arguments = build_argument_parser().parse_args(["--query", "nuclear deaths"])

        await HarvestFactChecksCommand().execute(app_context_mock, arguments)

        fact_check_service_mock.harvest_fact_checks.assert_awaited_once_with(
            ["nuclear deaths"], [], Path("data/factchecks.jsonl")
        )

import json
from argparse import ArgumentParser, Namespace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from arena.cli.telemetry_report import TelemetryReportCommand
from arena.models.telemetry import SpanKind, SpanModel, SpanStatus


def parse(arguments: list[str]) -> Namespace:
    argument_parser = ArgumentParser()
    TelemetryReportCommand().add_arguments(argument_parser)
    return argument_parser.parse_args(arguments)


class TestTelemetryReportCommand:
    @pytest.fixture
    def trace_directory(self, tmp_path: Path) -> Path:
        span = SpanModel(
            kind=SpanKind.TOOL,
            name="web_search",
            started_at=datetime(2026, 12, 15, tzinfo=UTC),
            duration_ms=25.0,
            status=SpanStatus.OK,
        )
        (tmp_path / "trace.jsonl").write_text(span.model_dump_json() + "\n")
        return tmp_path

    @pytest.mark.asyncio
    async def test_prints_markdown_tables(
        self, trace_directory: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        await TelemetryReportCommand().execute(
            MagicMock(), parse([str(trace_directory)])
        )

        output = capsys.readouterr().out
        assert output.startswith("# Telemetry\n")
        assert "| tool | web_search | 1 | 0 | 25.0 |" in output

    @pytest.mark.asyncio
    async def test_prints_json_when_asked(
        self, trace_directory: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        await TelemetryReportCommand().execute(
            MagicMock(), parse([str(trace_directory), "--json"])
        )

        assert json.loads(capsys.readouterr().out)["span_count"] == 1

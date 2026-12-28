from argparse import Namespace
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from arena.cli.compare_memory import CompareMemoryCommand
from arena.debate.memory import TrimmingMemory
from arena.debate.models import MemoryKind, MemoryResultModel
from tests.unit.debate.pretend import PretendMemory


class TestCompareMemoryCommand:
    @pytest.mark.asyncio
    async def test_execute_prints_one_line_for_each_memory(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        app_context_mock = MagicMock()
        app_context_mock.debate_settings.model_name = "small-model"
        output_file = tmp_path / "memory.jsonl"
        app_context_mock.build_debate_memory.side_effect = [
            PretendMemory(),
            TrimmingMemory(),
        ]

        await CompareMemoryCommand().execute(
            app_context_mock, Namespace(repeats=2, output_file=output_file)
        )

        summary_line, trimming_line = capsys.readouterr().out.splitlines()[-4:-2]
        assert summary_line.split()[:3] == ["summary", "12.0/12", "4.0/4"]
        assert trimming_line.split()[:3] == ["trimming", "0.0/12", "4.0/4"]
        saved = [
            MemoryResultModel.model_validate_json(line)
            for line in output_file.read_text(encoding="utf-8").splitlines()
        ]
        assert [(result.memory, len(result.runs)) for result in saved] == [
            (MemoryKind.SUMMARY, 2),
            (MemoryKind.TRIMMING, 2),
        ]
        assert saved[0].model_name == "small-model"

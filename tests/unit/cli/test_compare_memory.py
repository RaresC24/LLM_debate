from argparse import Namespace
from unittest.mock import MagicMock

import pytest

from arena.cli.compare_memory import CompareMemoryCommand
from arena.debate.memory import TrimmingMemory
from tests.unit.debate.pretend import PretendMemory


class TestCompareMemoryCommand:
    @pytest.mark.asyncio
    async def test_execute_prints_one_line_for_each_memory(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        app_context_mock = MagicMock()
        app_context_mock.build_debate_memory.side_effect = [
            PretendMemory(),
            TrimmingMemory(),
        ]

        await CompareMemoryCommand().execute(app_context_mock, Namespace(repeats=2))

        summary_line, trimming_line = capsys.readouterr().out.splitlines()[-2:]
        assert summary_line.split()[:3] == ["summary", "12.0/12", "4.0/4"]
        assert trimming_line.split()[:3] == ["trimming", "0.0/12", "4.0/4"]

from argparse import ArgumentParser, ArgumentTypeError
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from arena.cli.debate import DebateCommand, parse_positive_number
from arena.debate.models import MemoryKind
from tests.unit.debate.pretend import (
    PretendChecker,
    PretendJudge,
    PretendPlayer,
    build_host,
)


class TestDebateCommand:
    @pytest.mark.asyncio
    async def test_execute_prints_the_speeches_claims_and_winner(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        app_context_mock = MagicMock()
        app_context_mock.build_debate_host.return_value = build_host(
            {"PRO": PretendPlayer("PRO"), "CON": PretendPlayer("CON")},
            tmp_path / "debates.sqlite",
            PretendChecker(),
            judge=PretendJudge(),
        )
        argument_parser = ArgumentParser()
        DebateCommand().add_arguments(argument_parser)

        await DebateCommand().execute(
            app_context_mock,
            argument_parser.parse_args(
                ["Ban cars.", "--rounds", "1", "--fake", "--memory", "trimming"]
            ),
        )

        app_context_mock.build_debate_host.assert_called_once_with(
            use_fakes=True, memory_kind=MemoryKind.TRIMMING
        )
        output = capsys.readouterr().out
        assert "Motion: Ban cars." in output
        assert output.count("=== PRO, opening ===") == 1
        assert "[c1, PRO] Refuted-minor, open: PRO speech 1" in output
        assert "[c1, PRO] Refuted-minor, retracted: PRO speech 1" in output
        assert "Winner: tie" in output
        assert "The judge's summary: 2 claims, winner tie" in output

    @pytest.mark.parametrize("text", ["0", "-1", "two", "1.5"])
    def test_wrong_rounds_are_refused(self, text: str) -> None:
        with pytest.raises(ArgumentTypeError):
            parse_positive_number(text)

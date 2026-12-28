from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from arena.cli.e7 import E7Command
from arena.debate.models import E7DebateModel, E7PairModel
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException

LOAD_PAIRS_PATH = "arena.cli.e7.load_finished_pairs"


def build_app_context_mock(models: list[str], evidence: list[bool]) -> MagicMock:
    """A context whose evidence search finds something for some of the motions."""
    app_context_mock = MagicMock()
    app_context_mock.debate_settings.model_name = "small"
    app_context_mock.judge_model_name = "small"
    app_context_mock.verifier_settings.model = "big:latest"
    app_context_mock.verifier_settings.retrieval_method = "r3"
    health_service_mock = app_context_mock.build_health_service.return_value
    health_service_mock.check_health = AsyncMock()
    health_service_mock.check_model_server = AsyncMock(
        return_value=SimpleNamespace(models=models)
    )
    app_context_mock.rag_retrieval.search = AsyncMock(
        side_effect=[
            SimpleNamespace(evidence=["page"] if found else [])
            for found in [*evidence, True]
        ]
    )
    app_context_mock.build_e7_runner.return_value.run = AsyncMock(return_value=0)
    return app_context_mock


async def execute(app_context_mock: MagicMock, *arguments: str) -> None:
    argument_parser = ArgumentParser()
    E7Command().add_arguments(argument_parser)
    await E7Command().execute(app_context_mock, argument_parser.parse_args(arguments))


class TestE7Command:
    @pytest.mark.asyncio
    async def test_run_debates_only_the_motions_with_evidence(
        self, tmp_path: Path
    ) -> None:
        app_context_mock = build_app_context_mock(["small", "big"], [True, False, True])

        await execute(
            app_context_mock,
            *("run", "--motions", "3", "--seeds", "2", "--folder", str(tmp_path)),
        )

        app_context_mock.build_e7_runner.assert_called_once_with(tmp_path, 3, False)
        motions, seeds = app_context_mock.build_e7_runner.return_value.run.call_args[0]
        assert len(motions) == 2
        assert list(seeds) == [1, 2]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("models", "evidence", "problem"),
        [
            (["small"], [True], "models_missing"),
            (["small", "big"], [False], "reason"),
        ],
    )
    async def test_run_stops_before_the_first_debate_when_something_is_missing(
        self, tmp_path: Path, models: list[str], evidence: list[bool], problem: str
    ) -> None:
        app_context_mock = build_app_context_mock(models, evidence)

        with pytest.raises(AppException) as raised:
            await execute(
                app_context_mock, "run", "--motions", "1", "--folder", str(tmp_path)
            )

        assert raised.value.error_code is AppErrorCode.EXPERIMENT_NOT_READY
        assert raised.value.details is not None
        assert problem in raised.value.details[0]
        app_context_mock.build_e7_runner.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_fake_run_needs_only_the_debaters_model(
        self, tmp_path: Path
    ) -> None:
        app_context_mock = build_app_context_mock(["small"], [])

        await execute(
            app_context_mock,
            *("run", "--fake", "--motions", "1", "--folder", str(tmp_path)),
        )

        app_context_mock.rag_retrieval.search.assert_not_called()
        app_context_mock.build_e7_runner.assert_called_once_with(tmp_path, 3, True)

    @pytest.mark.asyncio
    async def test_report_prints_one_column_for_each_condition(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        debate = E7DebateModel(
            turns=[],
            claims=[],
            insults={"PRO": 0, "CON": 0},
            judge={"PRO": 75, "CON": 50},
            seconds=1,
        )
        pair = E7PairModel(
            motion_id="m", motion="Ban cars.", seed=1, silent=debate, live=debate
        )
        with patch(LOAD_PAIRS_PATH, return_value=[pair]):
            await execute(MagicMock(), "report", "--folder", str(tmp_path))

        lines = capsys.readouterr().out.splitlines()
        assert lines[1].split() == ["no", "verifier", "post-hoc", "live"]
        assert "1 / 0 / 0     1 / 0 / 0     1 / 0 / 0" in "\n".join(lines)
        # Without claims there is no share to show.
        assert any(
            line.split() == ["refuted", "per", "claim", "-", "-", "-"] for line in lines
        )

    @pytest.mark.asyncio
    async def test_report_without_debates_says_so(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        await execute(MagicMock(), "report", "--folder", str(tmp_path))

        assert "No finished debates" in capsys.readouterr().out

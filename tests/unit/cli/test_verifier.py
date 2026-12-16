import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from arena.app_context import AppContext
from arena.cli.app import CLI_FAILURE_EXIT_CODE, CLI_SUCCESS_EXIT_CODE, CommandLineApp
from arena.config.settings import get_settings
from arena.verifier.fakes import LOCAL
from arena.verifier.llm import FaultyBackend, MockBackend

SETUP_LOGGING_PATH = "arena.cli.app.setup_logging"
BUILD_BACKEND_PATH = "arena.app_context.AppContext.build_verifier_backend"
TEXT = "France gets 70% of its electricity from nuclear. We should copy them."


@pytest.fixture(autouse=True)
def setup_logging_mock() -> Iterator[MagicMock]:
    with patch(SETUP_LOGGING_PATH) as setup_logging_mock:
        yield setup_logging_mock


def run(*arguments: str) -> int:
    return CommandLineApp().run_command(["verifier", *arguments])


def test_extract_with_the_baseline_needs_no_model(capsys) -> None:
    assert run("extract", "--baseline", TEXT) == CLI_SUCCESS_EXIT_CODE
    lines = capsys.readouterr().out.splitlines()
    assert json.loads(lines[0])["text"] == (
        "France gets 70% of its electricity from nuclear."
    )
    assert lines[-1].startswith("-- 1 claims in")


@pytest.fixture
def fresh_settings() -> Iterator[None]:
    """get_settings() is cached: read the environment again, and forget it after."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_the_model_comes_from_the_settings_unless_given(
    monkeypatch, fresh_settings
) -> None:
    monkeypatch.setenv("VERIFIER__MODEL", "gemma4:e4b")
    asked: list[str] = []

    def backend(app_context: AppContext, model_name: str) -> FaultyBackend:
        asked.append(model_name)
        return FaultyBackend("unreachable")  # the regex fallback answers

    with patch(BUILD_BACKEND_PATH, backend):
        run("extract", TEXT)
        run("extract", "--model", "qwen3:8b", TEXT)
    assert asked == ["gemma4:e4b", "qwen3:8b"]


def test_check_on_the_fake_tools(capsys) -> None:
    passage = LOCAL[0]
    answers = [
        json.dumps(
            {
                "action": "tool",
                "tool": "retrieve_evidence",
                "args": {"query": "France electricity nuclear share"},
            }
        ),
        json.dumps(
            {
                "action": "verdict",
                "label": "refuted_minor",
                "quotes": [passage.quote],
                "urls": [],
                "rationale": "About 65%.",
            }
        ),
    ]
    with patch(BUILD_BACKEND_PATH, return_value=MockBackend(answers)):
        exit_code = run("check", "--tools", "fake", "--samples", "1", TEXT)
    out = capsys.readouterr().out
    assert exit_code == CLI_SUCCESS_EXIT_CODE
    assert '"label": "refuted_minor"' in out and "route: search" in out


def test_a_wrong_model_name_fails_the_command(caplog) -> None:
    with patch(BUILD_BACKEND_PATH, return_value=FaultyBackend("bad_model")):
        assert run("extract", TEXT) == CLI_FAILURE_EXIT_CODE


def test_python_m_arena_verifier_hands_over_to_main_s_command_line() -> None:
    import arena.verifier.__main__ as entry

    source = Path(entry.__file__).read_text(encoding="utf-8")
    assert 'CommandLineApp().run_command(["verifier", *sys.argv[1:]])' in source

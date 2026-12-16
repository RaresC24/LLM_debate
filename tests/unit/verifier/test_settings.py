import pytest

from arena.app_context import AppContext
from arena.config.settings import AppSettings
from arena.rag.models import Method
from arena.verifier.agent import ClaimAgent
from arena.verifier.fakes import fake_toolbox
from arena.verifier.settings import VerifierSettings


def test_the_defaults_are_the_verifier_as_tested():
    settings = VerifierSettings()
    assert settings.model == "qwen3:8b" and not settings.think
    assert (settings.max_tool_calls, settings.samples) == (8, 3)
    assert settings.retrieval_method is Method.RERANK


def test_the_settings_come_from_verifier_variables(monkeypatch):
    monkeypatch.setenv("VERIFIER__MODEL", "gemma4:e4b")
    monkeypatch.setenv("VERIFIER__THINK", "true")
    monkeypatch.setenv("VERIFIER__MAX_TOOL_CALLS", "12")
    monkeypatch.setenv("VERIFIER__RETRIEVAL_METHOD", "r7")
    settings = AppSettings().verifier
    assert settings.model == "gemma4:e4b" and settings.think
    assert (
        settings.max_tool_calls == 12 and settings.retrieval_method is Method.CORRECTIVE
    )


@pytest.mark.parametrize("name, value", [("MAX_TOOL_CALLS", "0"), ("SAMPLES", "10")])
def test_out_of_range_settings_are_refused(monkeypatch, name, value):
    monkeypatch.setenv(f"VERIFIER__{name}", value)
    with pytest.raises(ValueError):
        AppSettings()


@pytest.mark.asyncio
async def test_app_context_builds_the_verifier_from_the_settings(monkeypatch):
    monkeypatch.setenv("VERIFIER__MODEL", "gemma4:e4b")
    monkeypatch.setenv("VERIFIER__MAX_TOOL_CALLS", "4")
    monkeypatch.setenv("VERIFIER__SAMPLES", "1")
    async with AppContext.open(AppSettings()) as app_context:
        verifier = app_context.build_verifier(fake_toolbox())
    agent = verifier.checker
    assert isinstance(agent, ClaimAgent) and agent.max_calls == 4
    assert agent.voter is None  # 1 sample: no vote
    assert getattr(agent.model.backend, "model_name", None) == "gemma4:e4b"


def test_importing_the_settings_loads_nothing_heavy():
    import subprocess
    import sys

    code = (
        "import sys; import arena.config.settings; "
        "print('langgraph' in sys.modules, 'arena.verifier.agent' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.split()
    assert out == ["False", "False"]

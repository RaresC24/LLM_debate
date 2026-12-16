import os
import urllib.request

import pytest

from arena.verifier.fakes import fake_toolbox
from arena.verifier.fixed import FixedPipeline
from arena.verifier.llm import OpenAIBackend
from arena.verifier.models import Claim, ClaimKind, VerdictLabel

SERVER = os.getenv("ARENA_MODEL_SERVER", "http://localhost:11434/v1")
MODEL = os.getenv("ARENA_VERIFIER_MODEL", "qwen3:8b")

pytestmark = pytest.mark.live


def server_is_up() -> bool:
    try:
        urllib.request.urlopen(f"{SERVER}/models", timeout=3)
        return True
    except OSError:
        return False


def check(text: str):
    pipeline = FixedPipeline(OpenAIBackend(MODEL, SERVER), fake_toolbox())
    return pipeline.check(
        Claim(
            claim_id="t1-c1",
            turn_id="t1",
            text=text,
            kind=ClaimKind.FACTUAL,
            priority=1,
        )
    )


@pytest.mark.skipif(not server_is_up(), reason=f"no model server at {SERVER}")
def test_live_fixed_supports_what_the_local_evidence_says():
    run = check("Germany shut down its last three nuclear reactors in April 2023.")
    assert run.verdict.label is VerdictLabel.SUPPORTED
    assert [c.tool for c in run.calls] == ["retrieve_evidence"]


@pytest.mark.skipif(not server_is_up(), reason=f"no model server at {SERVER}")
def test_live_fixed_never_reaches_the_web_when_local_results_exist():
    # the agent searches the web here and refutes the claim; the fixed pipeline can't
    run = check("Germany's power-sector emissions rose in 2023.")
    assert "web_search" not in [c.tool for c in run.calls]
    assert run.verdict.label is not VerdictLabel.SUPPORTED

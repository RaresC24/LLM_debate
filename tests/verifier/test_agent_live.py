

import os
import urllib.request

import pytest

from arena.core.llm import OpenAIBackend
from arena.core.schemas import Claim, ClaimKind, VerdictLabel
from arena.verifier import ClaimAgent
from arena.verifier.fakes import LOCAL, WEB, fake_toolbox

SERVER = os.getenv("ARENA_MODEL_SERVER", "http://localhost:11434/v1")
MODEL = os.getenv("ARENA_VERIFIER_MODEL", "qwen3:8b")
KNOWN_URLS = {e.url for e in LOCAL + WEB}

pytestmark = pytest.mark.live


def server_is_up() -> bool:
    try:
        urllib.request.urlopen(f"{SERVER}/models", timeout=3)
        return True
    except OSError:
        return False


def check(text: str):
    agent = ClaimAgent(OpenAIBackend(MODEL, SERVER), fake_toolbox())
    return agent.check(Claim(claim_id="t1-c1", turn_id="t1", text=text,
                             kind=ClaimKind.FACTUAL, priority=1))


@pytest.mark.skipif(not server_is_up(), reason=f"no model server at {SERVER}")
def test_live_a_claim_the_local_evidence_supports():
    run = check("Germany shut down its last three nuclear reactors in April 2023.")
    assert run.verdict.label is VerdictLabel.SUPPORTED
    assert 1 <= len(run.calls) <= 8
    assert run.verdict.urls and set(run.verdict.urls) <= KNOWN_URLS


@pytest.mark.skipif(not server_is_up(), reason=f"no model server at {SERVER}")
def test_live_a_claim_only_the_web_refutes():
    run = check("Germany's power-sector emissions rose in 2023.")
    assert "web_search" in [c.tool for c in run.calls]
    assert run.verdict.label in (VerdictLabel.REFUTED_MINOR, VerdictLabel.REFUTED_MAJOR)

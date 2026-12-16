import os
import urllib.request

import pytest

from arena.verifier import make_verifier
from arena.verifier.fakes import fake_toolbox
from arena.verifier.llm import OpenAIBackend
from arena.verifier.models import ClaimKind, Side, Turn, VerdictLabel

SERVER = os.getenv("ARENA_MODEL_SERVER", "http://localhost:11434/v1")
MODEL = os.getenv("ARENA_VERIFIER_MODEL", "qwen3:8b")

pytestmark = pytest.mark.live


def server_is_up() -> bool:
    try:
        urllib.request.urlopen(f"{SERVER}/models", timeout=3)
        return True
    except OSError:
        return False


@pytest.mark.skipif(not server_is_up(), reason=f"no model server at {SERVER}")
def test_live_verify_turn():
    verifier = make_verifier(OpenAIBackend(MODEL, SERVER), fake_toolbox())
    verdicts = verifier.verify_turn(
        Turn(
            debate_id="live",
            turn_id="t1",
            speaker="B",
            side=Side.CON,
            round=1,
            text=(
                "Germany shut down its last three nuclear reactors in April 2023, and "
                "its "
                "power-sector emissions rose that year. By 2035 renewables will supply "
                "most of "
                "Europe. Honestly, nuclear fans are living in the past."
            ),
        )
    )
    pairs = [
        (c.kind, v.label) for c, v in zip(verifier.last_claims, verdicts, strict=True)
    ]
    labels = [label for _, label in pairs]
    assert 2 <= len(verdicts) <= 4
    assert VerdictLabel.SUPPORTED in labels
    assert VerdictLabel.REFUTED_MINOR in labels or VerdictLabel.REFUTED_MAJOR in labels
    assert all(
        label is VerdictLabel.UNVERIFIABLE
        for kind, label in pairs
        if kind is ClaimKind.PREDICTION
    )

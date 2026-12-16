import os
import urllib.request

import pytest

from arena.verifier import LLMClaimExtractor
from arena.verifier.llm import OpenAIBackend
from arena.verifier.models import ClaimKind, Side, Turn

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
def test_live_extraction():
    ex = LLMClaimExtractor(OpenAIBackend(MODEL, SERVER))
    claims = ex.extract(
        Turn(
            debate_id="live",
            turn_id="t1",
            speaker="A",
            side=Side.PRO,
            round=1,
            text=(
                "France gets 70% of its electricity from nuclear, and its "
                "emissions per kWh are ten times lower than Germany's. Any "
                "serious country should copy that. A 2023 MIT study shows "
                "modern reactors never fail. By 2040 nuclear will be the "
                "cheapest option."
            ),
        )
    )
    assert not ex.used_fallback
    assert 2 <= len(claims) <= 4
    assert claims[0].kind is ClaimKind.FACTUAL and claims[0].priority == 1
    assert any(x.named_source and "MIT" in x.named_source for x in claims)
    assert not any("should" in x.text.lower() for x in claims)

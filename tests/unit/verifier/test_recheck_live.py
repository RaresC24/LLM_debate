import os
import urllib.request

import pytest

from arena.verifier import ClaimAgent
from arena.verifier.fakes import PAGES, fake_toolbox
from arena.verifier.llm import OpenAIBackend
from arena.verifier.models import Claim, ClaimKind, Page, Verdict, VerdictLabel
from arena.verifier.recheck import recheck

SERVER = os.getenv("ARENA_MODEL_SERVER", "http://localhost:11434/v1")
MODEL = os.getenv("ARENA_VERIFIER_MODEL", "qwen3:8b")

pytestmark = pytest.mark.live


def server_is_up() -> bool:
    try:
        urllib.request.urlopen(f"{SERVER}/models", timeout=3)
        return True
    except OSError:
        return False


def claim(text: str, source: str | None = None) -> Claim:
    return Claim(
        claim_id="t2-c1",
        turn_id="t2",
        text=text,
        kind=ClaimKind.FACTUAL,
        priority=1,
        named_source=source,
    )


@pytest.mark.skipif(not server_is_up(), reason=f"no model server at {SERVER}")
def test_live_a_defence_with_the_right_evidence_overturns_a_wrong_refutation():
    agent = ClaimAgent(OpenAIBackend(MODEL, SERVER), fake_toolbox())
    wrong = Verdict(
        claim_id="t2-c1",
        label=VerdictLabel.REFUTED_MAJOR,
        quotes=["x" * 25],
        rationale="A mistaken refutation.",
        confidence=1.0,
    )
    result = recheck(
        agent,
        claim("Germany shut down its last three nuclear reactors in April 2023."),
        wrong,
        "Germany completed its nuclear exit on 15 April 2023; check the records.",
    )
    assert (
        result.outcome == "overturned"
        and result.verdict.label is VerdictLabel.SUPPORTED
    )


@pytest.mark.skipif(not server_is_up(), reason=f"no model server at {SERVER}")
def test_live_providing_the_source_overturns_the_fabricated_source_rule():
    study = Page(
        url="https://example.org/evidence/mit-reactor-study",
        title="MIT reactor reliability study 2023",
        text="A 2023 MIT study of modern reactors found no core failures in 40 years "
        "of operating data.",
    )
    mit = claim(
        "A 2023 MIT study shows modern reactors never fail.", "a 2023 MIT study"
    )
    first = ClaimAgent(OpenAIBackend(MODEL, SERVER), fake_toolbox()).check(mit).verdict
    assert (
        first.label is VerdictLabel.REFUTED_MAJOR and not first.quotes
    )  # the rule fired
    # the debater supplies a page the first search never surfaced
    agent = ClaimAgent(
        OpenAIBackend(MODEL, SERVER), fake_toolbox(pages=[*PAGES, study])
    )
    result = recheck(agent, mit, first, f"The study is published here: {study.url}")
    assert result.outcome == "overturned"

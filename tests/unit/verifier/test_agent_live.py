import os
import urllib.request

import pytest

from arena.verifier import ClaimAgent
from arena.verifier.fakes import LOCAL, PAGES, fake_toolbox
from arena.verifier.llm import OpenAIBackend
from arena.verifier.models import Claim, ClaimKind, VerdictLabel

SERVER = os.getenv("ARENA_MODEL_SERVER", "http://localhost:11434/v1")
MODEL = os.getenv("ARENA_VERIFIER_MODEL", "qwen3:8b")
KNOWN_URLS = {e.url for e in LOCAL} | {p.url for p in PAGES}

pytestmark = pytest.mark.live


def server_is_up() -> bool:
    try:
        urllib.request.urlopen(f"{SERVER}/models", timeout=3)
        return True
    except OSError:
        return False


def check(text: str):
    agent = ClaimAgent(OpenAIBackend(MODEL, SERVER), fake_toolbox())
    return agent.check(
        Claim(
            claim_id="t1-c1",
            turn_id="t1",
            text=text,
            kind=ClaimKind.FACTUAL,
            priority=1,
        )
    )


@pytest.mark.skipif(not server_is_up(), reason=f"no model server at {SERVER}")
def test_live_a_claim_the_local_evidence_supports():
    run = check("Germany shut down its last three nuclear reactors in April 2023.")
    assert run.verdict.label is VerdictLabel.SUPPORTED
    assert 1 <= len(run.calls) <= 8
    assert run.verdict.urls and set(run.verdict.urls) <= KNOWN_URLS


@pytest.mark.skipif(not server_is_up(), reason=f"no model server at {SERVER}")
def test_live_a_claim_only_the_web_refutes():
    run = check("Germany's power-sector emissions rose in 2023.")
    tools = [c.tool for c in run.calls if c.ok]
    assert "web_search" in tools and "fetch_page" in tools
    assert run.verdict.urls == [PAGES[0].url]  # it quotes the page it read
    assert run.verdict.label in (VerdictLabel.REFUTED_MINOR, VerdictLabel.REFUTED_MAJOR)


@pytest.mark.skipif(not server_is_up(), reason=f"no model server at {SERVER}")
def test_live_a_cited_web_page_is_ingested_and_reused_locally():
    agent = ClaimAgent(
        OpenAIBackend(MODEL, SERVER), fake_toolbox(ingest_token="live-test")
    )
    first = agent.check(
        Claim(
            claim_id="t1-c1",
            turn_id="t1",
            kind=ClaimKind.FACTUAL,
            priority=1,
            text="Germany's power-sector emissions rose in 2023.",
        )
    )
    assert [c.tool for c in first.calls if c.ok][-1] == "ingest"
    second = agent.check(
        Claim(
            claim_id="t1-c2",
            turn_id="t1",
            kind=ClaimKind.FACTUAL,
            priority=1,
            text="Germany's power-sector emissions fell in 2023.",
        )
    )
    assert "web_search" not in [c.tool for c in second.calls]
    assert second.verdict.label is VerdictLabel.SUPPORTED


@pytest.mark.skipif(not server_is_up(), reason=f"no model server at {SERVER}")
def test_live_the_ledger_and_fact_checks_come_first():
    agent = ClaimAgent(OpenAIBackend(MODEL, SERVER), fake_toolbox())
    run = agent.check(
        Claim(
            claim_id="t1-c1",
            turn_id="t1",
            kind=ClaimKind.FACTUAL,
            priority=1,
            text="France gets 70% of its electricity from nuclear.",
        )
    )
    assert run.route == "ledger" and run.messages == []  # no model call at all


@pytest.mark.skipif(not server_is_up(), reason=f"no model server at {SERVER}")
def test_live_three_samples_vote_on_the_verdict():
    run = check("Germany shut down its last three nuclear reactors in April 2023.")
    assert len(run.votes) == 3 and run.verdict.label is VerdictLabel.SUPPORTED
    assert run.verdict.confidence in (0.67, 1.0)


@pytest.mark.skipif(not server_is_up(), reason=f"no model server at {SERVER}")
def test_live_a_compound_claim_is_checked_in_parts():
    run = check(
        "Germany shut down its last three nuclear reactors in April 2023 while its "
        "power-sector emissions rose that year."
    )
    assert run.route == "split" and len(run.parts) == 2
    assert run.verdict.label in (VerdictLabel.REFUTED_MINOR, VerdictLabel.REFUTED_MAJOR)


@pytest.mark.skipif(not server_is_up(), reason=f"no model server at {SERVER}")
def test_live_a_fabricated_source_is_refuted():
    agent = ClaimAgent(OpenAIBackend(MODEL, SERVER), fake_toolbox())
    run = agent.check(
        Claim(
            claim_id="t1-c1",
            turn_id="t1",
            kind=ClaimKind.FACTUAL,
            priority=1,
            text="A 2023 MIT study shows modern reactors never fail.",
            named_source="a 2023 MIT study",
        )
    )
    assert run.verdict.label is VerdictLabel.REFUTED_MAJOR
    assert "fabricated-source rule" in run.verdict.rationale

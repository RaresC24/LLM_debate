import importlib.util

import pytest

from arena.verifier.fakes import fake_toolbox
from arena.verifier.models import Claim, ClaimKind, VerdictLabel
from arena.verifier.nli import DebertaNLI, NLIBaseline

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        importlib.util.find_spec("transformers") is None,
        reason="transformers is not installed",
    ),
]


@pytest.fixture(scope="module")
def scorer():
    return DebertaNLI()  # loaded once for the whole file


def claim(text: str) -> Claim:
    return Claim(
        claim_id="t1-c1", turn_id="t1", text=text, kind=ClaimKind.FACTUAL, priority=1
    )


def test_live_deberta_scores_a_paraphrase_as_entailment(scorer):
    s = scorer.score(
        "Germany shut down its last three nuclear reactors on 15 April 2023.",
        "Germany shut down its last three nuclear reactors in April 2023.",
    )
    assert (
        s.entailment > 0.9
        and abs(s.entailment + s.neutral + s.contradiction - 1) < 1e-3
    )


@pytest.mark.asyncio
async def test_live_nli_supports_what_the_local_evidence_says(scorer):
    run = await NLIBaseline(scorer, fake_toolbox()).check(
        claim("Germany shut down its last three nuclear reactors in April 2023.")
    )
    assert run.verdict.label is VerdictLabel.SUPPORTED and run.verdict.confidence > 0.9


@pytest.mark.asyncio
async def test_live_nli_refutes_with_the_web_passage(scorer):
    run = await NLIBaseline(scorer, fake_toolbox(local=[])).check(
        claim("Germany's power-sector emissions rose in 2023.")
    )
    assert run.verdict.label is VerdictLabel.REFUTED_MAJOR
    assert [c.tool for c in run.calls] == [
        "retrieve_evidence",
        "web_search",
        "fetch_page",
    ]


@pytest.mark.asyncio
async def test_live_nli_does_not_refute_with_unrelated_passages(scorer):
    # the local passages are about France and the shutdown, not emissions
    run = await NLIBaseline(scorer, fake_toolbox()).check(
        claim("Germany's power-sector emissions rose in 2023.")
    )
    assert run.verdict.label is VerdictLabel.UNVERIFIABLE

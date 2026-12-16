import json
import subprocess
import sys

import pytest

from arena.verifier import LLMClaimExtractor, Verifier
from arena.verifier.fakes import LOCAL, PAGES, fake_toolbox
from arena.verifier.llm import MockBackend
from arena.verifier.models import Claim, ClaimKind, Side, Turn, VerdictLabel
from arena.verifier.nli import DebertaNLI, NLIBaseline, NLIScores, scores_from_probs

SHUTDOWN, FRANCE = LOCAL[1], LOCAL[0]
NEUTRAL = NLIScores(0.05, 0.90, 0.05)


class FakeNLI:
    """Scores by the first rule whose text appears in the premise; neutral otherwise."""

    def __init__(self, *rules: tuple[str, NLIScores]):
        self.rules = rules
        self.calls: list[tuple[str, str]] = []

    def score(self, premise: str, hypothesis: str) -> NLIScores:
        self.calls.append((premise, hypothesis))
        return next((s for text, s in self.rules if text in premise), NEUTRAL)


def claim(
    text: str = "Germany shut down its last three nuclear reactors in April 2023.",
    kind: ClaimKind = ClaimKind.FACTUAL,
) -> Claim:
    return Claim(claim_id="t1-c1", turn_id="t1", text=text, kind=kind, priority=1)


def baseline(*rules, tools=None, **kw) -> tuple[NLIBaseline, FakeNLI]:
    scorer = FakeNLI(*rules)
    return NLIBaseline(scorer, tools or fake_toolbox(), **kw), scorer


# ---- the label ----


@pytest.mark.asyncio
async def test_supported_when_the_evidence_entails_the_claim():
    nli, _ = baseline(("Germany shut down", NLIScores(0.97, 0.02, 0.01)))
    run = await nli.check(claim())
    assert (
        run.verdict.label is VerdictLabel.SUPPORTED and run.verdict.confidence == 0.97
    )
    assert run.verdict.quotes == [SHUTDOWN.quote] and run.verdict.urls == [SHUTDOWN.url]
    assert [c.tool for c in run.calls] == ["retrieve_evidence"]


@pytest.mark.asyncio
async def test_refuted_when_the_evidence_contradicts_the_claim():
    nli, _ = baseline(("Germany shut down", NLIScores(0.01, 0.02, 0.97)))
    run = await nli.check(
        claim("Germany shut down its last three nuclear reactors in 2021.")
    )
    assert (
        run.verdict.label is VerdictLabel.REFUTED_MAJOR
        and run.verdict.confidence == 0.97
    )


@pytest.mark.asyncio
async def test_unverifiable_when_neither_is_strong_enough():
    nli, _ = baseline(("Germany shut down", NLIScores(0.40, 0.35, 0.25)))
    run = await nli.check(claim())
    assert run.verdict.label is VerdictLabel.UNVERIFIABLE
    assert run.verdict.confidence == 0.35 and run.verdict.quotes == []


@pytest.mark.asyncio
async def test_when_both_are_strong_the_larger_wins():
    nli, _ = baseline(("Germany shut down", NLIScores(0.45, 0.0, 0.55)), threshold=0.4)
    assert (await nli.check(claim())).verdict.label is VerdictLabel.REFUTED_MAJOR


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "threshold, label",
    [(0.5, VerdictLabel.SUPPORTED), (0.9, VerdictLabel.UNVERIFIABLE)],
)
async def test_the_threshold(threshold, label):
    nli, _ = baseline(
        ("Germany shut down", NLIScores(0.7, 0.2, 0.1)), threshold=threshold
    )
    assert (await nli.check(claim())).verdict.label is label


# ---- what is scored ----


@pytest.mark.asyncio
async def test_the_claim_is_scored_against_all_passages_together_then_each_alone():
    nli, scorer = baseline()
    run = await nli.check(claim())
    passages = [e.quote for e in run.evidence]
    assert len(passages) == 2
    assert scorer.calls == [(" ".join(passages), claim().text)] + [
        (p, claim().text) for p in passages
    ]  # premise = evidence, hypothesis = the claim


@pytest.mark.asyncio
async def test_the_verdict_quotes_the_clearest_passage_not_the_first():
    nli, _ = baseline(
        ("France", NLIScores(0.0, 0.1, 0.9)),
        ("Germany shut down", NLIScores(0.0, 0.6, 0.4)),
    )
    run = await nli.check(
        claim()
    )  # finds the shutdown passage first, then the France one
    assert run.verdict.label is VerdictLabel.REFUTED_MAJOR
    assert run.verdict.quotes == [FRANCE.quote]
    assert "the clearest passage is [2]" in run.verdict.rationale


@pytest.mark.asyncio
async def test_the_scores_are_kept_for_traces():
    nli, _ = baseline(("Germany shut down", NLIScores(0.97, 0.02, 0.01)))
    await nli.check(claim())
    assert nli.last_joint == NLIScores(0.97, 0.02, 0.01)
    assert [e.url for _, e in nli.last_scores] == [SHUTDOWN.url, FRANCE.url]


# ---- the searches (the same as the fixed pipeline) ----


@pytest.mark.asyncio
async def test_the_web_is_searched_only_when_the_local_search_finds_nothing():
    nli, _ = baseline(
        ("emissions fell", NLIScores(0.0, 0.0, 1.0)), tools=fake_toolbox(local=[])
    )
    run = await nli.check(claim("Germany's power-sector emissions rose in 2023."))
    assert [c.tool for c in run.calls] == [
        "retrieve_evidence",
        "web_search",
        "fetch_page",
    ]
    assert run.verdict.label is VerdictLabel.REFUTED_MAJOR and run.verdict.urls == [
        PAGES[0].url
    ]
    assert run.verdict.quotes[0].startswith("Germany's power-sector emissions fell")


@pytest.mark.asyncio
async def test_no_evidence_means_nothing_is_scored():
    nli, scorer = baseline(tools=fake_toolbox(local=[], pages=[]))
    run = await nli.check(claim("Bananas cost twice as much in Peru as in 2010."))
    assert run.verdict.label is VerdictLabel.UNVERIFIABLE and scorer.calls == []


@pytest.mark.asyncio
async def test_a_prediction_makes_no_call_at_all():
    nli, scorer = baseline()
    run = await nli.check(
        claim("By 2040 nuclear will be the cheapest source.", ClaimKind.PREDICTION)
    )
    assert run.verdict.label is VerdictLabel.UNVERIFIABLE
    assert run.calls == [] and scorer.calls == []


# ---- the real scorer, without loading it ----


@pytest.mark.parametrize(
    "id2label",
    [
        {0: "entailment", 1: "neutral", 2: "contradiction"},
        {0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"},
    ],
)
def test_scores_are_named_by_the_models_own_labels(id2label):
    probs = [0.7, 0.2, 0.1]
    scores = scores_from_probs(probs, id2label)
    assert scores == NLIScores(**{id2label[i].lower(): p for i, p in enumerate(probs)})


def test_the_model_is_not_loaded_until_it_is_used():
    assert DebertaNLI()._model is None


def test_importing_the_baseline_needs_no_pytorch():
    code = "import sys, arena.verifier.nli; print('torch' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False"


@pytest.mark.asyncio
async def test_it_plugs_into_verify_turn():
    extracted = json.dumps(
        {
            "claims": [
                {
                    "text": claim().text,
                    "kind": "factual",
                    "priority": 1,
                    "named_source": None,
                }
            ]
        }
    )
    nli, _ = baseline(("Germany shut down", NLIScores(0.97, 0.02, 0.01)))
    v = Verifier(LLMClaimExtractor(MockBackend([extracted])), nli)
    verdicts = await v.verify_turn(
        Turn(
            debate_id="d1",
            turn_id="t1",
            speaker="A",
            side=Side.PRO,
            round=1,
            text=claim().text,
        )
    )
    assert [x.label for x in verdicts] == [VerdictLabel.SUPPORTED]

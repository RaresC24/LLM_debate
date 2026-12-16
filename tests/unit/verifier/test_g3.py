from collections import Counter
from collections.abc import Set as AbstractSet

import pytest

from arena.verifier.agent import AgentRun
from arena.verifier.claims import is_grounded
from arena.verifier.g3 import (
    TYPES,
    G3Row,
    evaluate,
    g3_toolbox,
    load_g3,
    load_g3_evidence,
    match,
)
from arena.verifier.models import Claim, ClaimKind, Turn, Verdict, VerdictLabel
from arena.verifier.sources import mentions, source_names
from arena.verifier.tools import ToolBudget

DEBATES = load_g3()
EVIDENCE = load_g3_evidence()


# ---- the data itself ----


def test_ten_debates_with_five_planted_claims_each():
    assert len(DEBATES) == 10
    for d in DEBATES:
        assert len(d.turns) == 4
        assert sorted(c.type for c in d.claims if c.planted) == sorted(
            TYPES
        )  # one of each
        assert [c.type for c in d.claims if not c.planted] == ["true"]


def test_totals():
    claims = [c for d in DEBATES for c in d.claims]
    assert Counter(c.planted for c in claims) == {True: 50, False: 10}
    assert len(EVIDENCE) == 41


@pytest.mark.parametrize("debate", DEBATES, ids=lambda d: d.debate_id)
def test_every_claim_is_in_its_turn_and_no_turn_has_more_than_4(debate):
    texts = {t["turn_id"]: t["text"] for t in debate.turns}
    for c in debate.claims:
        assert is_grounded(c.claim, texts[c.turn_id]), c.id
    assert max(Counter(c.turn_id for c in debate.claims).values()) <= 4


def test_expected_labels_follow_the_type():
    expected = {
        "number_far_off": "refuted_major",
        "number_slightly_off": "refuted_minor",
        "wrong_date": "refuted_minor",
        "reversed": "refuted_major",
        "invented_source": "refuted_major",
        "true": "supported",
    }
    assert all(c.expected.value == expected[c.type] for d in DEBATES for c in d.claims)


@pytest.mark.asyncio
async def test_every_claim_but_an_invented_source_has_evidence_that_can_be_found():
    box = g3_toolbox(EVIDENCE)
    for c in (c for d in DEBATES for c in d.claims):
        if c.type == "invented_source":
            assert c.evidence == []
            continue
        found = (
            await box.call(
                "retrieve_evidence", {"query": c.claim, "k": 3}, ToolBudget()
            )
        ).evidence
        assert {EVIDENCE[e].url for e in c.evidence} & {e.url for e in found}, c.id


def test_no_invented_source_appears_anywhere_in_the_evidence():
    for c in (c for d in DEBATES for c in d.claims if c.type == "invented_source"):
        name = c.claim.split(" found")[0].split(", ")[0]
        names = source_names(name)
        assert names and not any(
            mentions(f"{e.title} {e.quote}", names) for e in EVIDENCE.values()
        ), c.id


@pytest.mark.asyncio
async def test_the_g3_toolbox_has_no_web_ledger_or_fact_checks():
    box = g3_toolbox(EVIDENCE)
    for tool, args in [
        ("web_search", {"query": "Germany power emissions 2023"}),
        ("ledger_lookup", {"claim": "France gets 90% of its electricity."}),
        ("factcheck_lookup", {"claim": "Germany's emissions rose in 2023."}),
    ]:
        assert (await box.call(tool, args, ToolBudget())).data == []


# ---- matching and scoring ----


def claim(text: str, n: int = 1) -> Claim:
    return Claim(
        claim_id=f"t1-c{n}", turn_id="t1", text=text, kind=ClaimKind.FACTUAL, priority=1
    )


def test_a_reworded_claim_is_matched_and_an_unrelated_one_is_not():
    gold = "France gets 90% of its electricity from nuclear power."
    claims = [
        claim("Germany shut down its reactors in April 2023.", 1),
        claim("France gets 90% of its electricity from nuclear.", 2),
    ]
    assert match(gold, claims) == 1
    assert match(gold, [claim("Solar is cheap.")]) is None


class ScriptedVerifier:
    """Extracts the gold claims of each turn and labels them from a script."""

    def __init__(
        self,
        debate,
        labels: dict[str, VerdictLabel],
        drop: AbstractSet[str] = frozenset(),
    ):
        self.debate, self.labels, self.drop = debate, labels, drop
        self.last_claims, self.last_runs = [], []

    async def verify_turn(self, turn: Turn) -> list[Verdict]:
        gold = [
            c
            for c in self.debate.claims
            if c.turn_id == turn.turn_id and c.id not in self.drop
        ]
        self.last_claims = [claim(c.claim, n) for n, c in enumerate(gold, start=1)]
        self.last_runs = [
            AgentRun(
                Verdict(
                    claim_id=f"t1-c{n}",
                    label=self.labels[c.id],
                    rationale="x",
                    confidence=1.0,
                )
            )
            for n, c in enumerate(gold, start=1)
        ]
        return [r.verdict for r in self.last_runs]


@pytest.mark.asyncio
async def test_the_metrics():
    debate = DEBATES[0]
    labels = {c.id: VerdictLabel.REFUTED_MAJOR for c in debate.claims}
    true_id = next(c.id for c in debate.claims if not c.planted)
    slightly = next(c.id for c in debate.claims if c.type == "number_slightly_off")
    labels[true_id] = VerdictLabel.SUPPORTED
    labels[slightly] = VerdictLabel.UNVERIFIABLE  # one miss
    missed = next(c.id for c in debate.claims if c.type == "wrong_date")
    report = await evaluate(ScriptedVerifier(debate, labels, drop={missed}), [debate])
    m = report.metrics()
    assert m["planted"] == 5 and m["true"] == 1
    assert m["detection_recall"] == 0.6  # 3 of 5
    assert m["recall_by_type"]["number_slightly_off"] == 0.0
    assert m["recall_by_type"]["wrong_date"] == 0.0  # not even extracted
    assert m["recall_by_type"]["reversed"] == 1.0
    assert m["extracted"] == round(5 / 6, 3)
    assert m["false_alarms"] == 0.0 and m["true_supported"] == 1.0
    assert (
        m["exact_label"] == 0.6
    )  # far off, reversed, invented source: major, as expected


def test_a_refuted_true_claim_is_a_false_alarm():
    row = G3Row(
        "g3-01",
        "x",
        "true",
        False,
        "supported",
        "found",
        "refuted_minor",
        1.0,
        "search",
    )
    assert row.detected

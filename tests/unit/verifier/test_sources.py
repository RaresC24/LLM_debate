import json

import pytest

from arena.verifier import ClaimAgent
from arena.verifier.fakes import LOCAL, fake_toolbox
from arena.verifier.llm import MockBackend
from arena.verifier.models import Claim, ClaimKind, VerdictLabel
from arena.verifier.sources import mentions, source_names

MIT_CLAIM = "A 2023 MIT study shows modern reactors never fail."


@pytest.mark.parametrize(
    "source, names",
    [
        ("a 2023 MIT study", ["MIT"]),
        ("the IEA", ["IEA"]),
        ("the IEA's report", ["IEA"]),
        ("the International Energy Agency", ["International", "Energy", "Agency"]),
        ("A study by the WHO", ["WHO"]),
        ("Eurostat", ["Eurostat"]),
        ("a recent study", []),  # not a specific source: the rule doesn't apply
        ("experts", []),
    ],
)
def test_source_names(source, names):
    assert source_names(source) == names


@pytest.mark.parametrize(
    "text, names, found",
    [
        ("The IEA's World Energy Outlook 2023 found ...", ["IEA"], True),
        ("the iea found", ["IEA"], False),  # an acronym must match exactly
        ("Researchers at MITRE said", ["MIT"], False),  # whole words only
        (
            "International energy agency data",
            ["International", "Energy", "Agency"],
            True,
        ),
        (
            "The International Monetary Fund",
            ["International", "Energy", "Agency"],
            False,
        ),
        ("anything", [], False),
    ],
)
def test_mentions(text, names, found):
    assert mentions(text, names) is found


def claim(text: str = MIT_CLAIM, source: str | None = "a 2023 MIT study") -> Claim:
    return Claim(
        claim_id="t1-c1",
        turn_id="t1",
        text=text,
        kind=ClaimKind.FACTUAL,
        priority=1,
        named_source=source,
    )


def tool(name="retrieve_evidence", **args) -> str:
    return json.dumps(
        {"action": "tool", "tool": name, "args": args or {"query": "reactors fail"}}
    )


def verdict(label="unverifiable", quotes=()) -> str:
    return json.dumps(
        {
            "action": "verdict",
            "label": label,
            "quotes": list(quotes),
            "urls": [],
            "rationale": "Nothing settles it.",
        }
    )


def agent(answers, **kw) -> tuple[ClaimAgent, MockBackend]:
    backend = MockBackend(list(answers))
    kw = {
        "samples": 1,
        "decompose": False,
        "use_ledger": False,
        "use_factchecks": False,
        **kw,
    }
    return ClaimAgent(backend, fake_toolbox(), **kw), backend


@pytest.mark.asyncio
async def test_a_source_with_no_trace_even_on_the_web_is_refuted():
    ag, _ = agent([tool(), verdict()])
    run = await ag.check(claim())
    assert (
        run.verdict.label is VerdictLabel.REFUTED_MAJOR
        and run.verdict.confidence == 1.0
    )
    assert (
        'cites "a 2023 MIT study", but no trace of that source was found'
        in run.verdict.rationale
    )
    assert "overturn this by providing the source" in run.verdict.rationale
    assert run.calls[-1].tool == "web_search"
    assert run.calls[-1].args["query"] == f"a 2023 MIT study {MIT_CLAIM}"


@pytest.mark.asyncio
async def test_a_source_that_exists_on_the_web_is_not_refuted():
    text = "According to the IEA, Germany imports 40% of its gas from Norway."
    ag, _ = agent([tool(query="Germany gas imports Norway"), verdict()])
    run = await ag.check(claim(text, "the IEA"))
    # the IEA exists, so the claim is left unverifiable rather than refuted
    assert run.verdict.label is VerdictLabel.UNVERIFIABLE
    assert run.calls[-1].tool == "web_search"


@pytest.mark.asyncio
async def test_a_source_already_in_the_evidence_needs_no_search():
    local = [LOCAL[1].model_copy(update={"title": "MIT energy brief"})]
    backend = MockBackend([tool(query="Germany nuclear reactors"), verdict()])
    agent_ = ClaimAgent(
        backend,
        fake_toolbox(local=local),
        samples=1,
        decompose=False,
        use_ledger=False,
        use_factchecks=False,
    )
    run = await agent_.check(claim("A 2023 MIT study says Germany shut its reactors."))
    assert run.verdict.label is VerdictLabel.UNVERIFIABLE
    assert "web_search" not in [c.tool for c in run.calls]


@pytest.mark.asyncio
async def test_the_rule_needs_an_unverifiable_verdict():
    ag, _ = agent(
        [
            tool(query="Germany nuclear reactors shut down"),
            verdict("supported", [LOCAL[1].quote]),
        ]
    )
    run = await ag.check(
        claim(
            "A 2023 MIT study says Germany shut down its last three reactors.",
        )
    )
    assert run.verdict.label is VerdictLabel.SUPPORTED
    assert "web_search" not in [c.tool for c in run.calls]


@pytest.mark.asyncio
@pytest.mark.parametrize("source", [None, "a recent study"])
async def test_the_rule_needs_a_specific_source(source):
    ag, _ = agent([tool(), verdict()])
    run = await ag.check(claim(source=source))
    assert run.verdict.label is VerdictLabel.UNVERIFIABLE


@pytest.mark.asyncio
async def test_the_rule_can_be_switched_off():
    ag, _ = agent([tool(), verdict()], check_sources=False)
    assert (await ag.check(claim())).verdict.label is VerdictLabel.UNVERIFIABLE

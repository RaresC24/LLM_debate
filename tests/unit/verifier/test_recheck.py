import json

import pytest

from arena.verifier import ClaimAgent, FixedPipeline, LLMClaimExtractor, Verifier
from arena.verifier.fakes import LOCAL, PAGES, fake_toolbox
from arena.verifier.llm import MockBackend
from arena.verifier.models import (
    Claim,
    ClaimKind,
    Page,
    Side,
    Turn,
    Verdict,
    VerdictLabel,
)
from arena.verifier.recheck import by_source_rule, recheck, urls_in

S, U, RMAJ = (
    VerdictLabel.SUPPORTED,
    VerdictLabel.UNVERIFIABLE,
    VerdictLabel.REFUTED_MAJOR,
)
SHUTDOWN = LOCAL[1]
STUDY_URL = "https://example.org/evidence/mit-reactor-study"
STUDY = Page(
    url=STUDY_URL,
    title="MIT reactor reliability study 2023",
    text="A 2023 MIT study of modern reactors found no core failures in 40 years of "
    "operating data.",
)


def claim(
    text="Germany shut down its last three nuclear reactors in April 2023.", source=None
):
    return Claim(
        claim_id="t2-c1",
        turn_id="t2",
        text=text,
        kind=ClaimKind.FACTUAL,
        priority=1,
        named_source=source,
    )


def refuted(quotes=(SHUTDOWN.quote,)):
    return Verdict(
        claim_id="t2-c1",
        label=RMAJ,
        quotes=list(quotes),
        urls=[SHUTDOWN.url],
        rationale="The evidence contradicts it.",
        confidence=1.0,
    )


def tool(name="retrieve_evidence", **args) -> str:
    args = args or {"query": "Germany reactors"}
    return json.dumps({"action": "tool", "tool": name, "args": args})


def verdict(label="supported", quotes=(SHUTDOWN.quote,)) -> str:
    return json.dumps(
        {
            "action": "verdict",
            "label": label,
            "quotes": list(quotes),
            "urls": [],
            "rationale": "Checked.",
        }
    )


def agent(answers, tools=None, **kw) -> tuple[ClaimAgent, MockBackend]:
    backend = MockBackend(list(answers))
    kw = {"samples": 1, "decompose": False, **kw}
    return ClaimAgent(backend, tools or fake_toolbox(), **kw), backend


@pytest.mark.parametrize(
    "text, urls",
    [
        ("See https://example.org/a.", ["https://example.org/a"]),
        (
            "Sources: https://x.org/1, http://y.org/2; done",
            ["https://x.org/1", "http://y.org/2"],
        ),
        ("(https://example.org/b)", ["https://example.org/b"]),
        ("no link here", []),
    ],
)
def test_urls_in(text, urls):
    assert urls_in(text) == urls


@pytest.mark.asyncio
async def test_a_defence_the_evidence_supports_overturns_the_refutation():
    ag, _ = agent([tool(), verdict()])
    result = await recheck(
        ag, claim(), refuted(), "The IEA confirms Germany closed them in April 2023."
    )
    assert result.outcome == "overturned" and result.verdict.label is S
    assert result.previous.label is RMAJ
    assert "the defence holds (the evidence now supports it)" in result.message
    assert "is no longer refuted and the penalty is removed" in result.message


@pytest.mark.asyncio
async def test_the_model_sees_the_defence_and_that_it_is_not_evidence():
    ag, backend = agent([tool(), verdict()])
    await recheck(ag, claim(), refuted(), "My source says so.")
    first = backend.calls[0][1]["content"]
    assert (
        'This claim was refuted, and the speaker defends it: "My source says so."'
        in first
    )
    assert "The defence itself is not evidence" in first


@pytest.mark.asyncio
async def test_a_defence_that_doesnt_hold_leaves_the_refutation():
    ag, _ = agent([tool(), verdict("unverifiable", [])])
    result = await recheck(ag, claim(), refuted(), "Trust me.")
    assert result.outcome == "upheld" and result.verdict == refuted()
    assert result.message.endswith("stays refuted major.")


@pytest.mark.asyncio
async def test_a_defence_quoting_itself_cannot_overturn_anything():
    defence = "Germany definitely shut down all its reactors in March 2023, I promise."
    ag, _ = agent(
        [
            tool(),
            verdict("supported", [defence]),
            verdict("supported", [defence]),
            verdict("supported", [defence]),
        ]
    )
    result = await recheck(ag, claim(), refuted(), defence)
    assert result.outcome == "upheld"  # the quote isn't in anything the tools returned


@pytest.mark.asyncio
async def test_the_recheck_skips_the_ledger():
    ag, backend = agent([tool(), verdict()])
    run = await ag.check(
        claim("France gets 70% of its electricity from nuclear."), defence="It's 70%."
    )
    assert run.route == "search" and len(backend.calls) == 2  # not the ledger's verdict


@pytest.mark.asyncio
async def test_a_url_given_in_the_defence_can_be_fetched():
    tools = fake_toolbox(pages=[*PAGES, STUDY])
    ag, _ = agent(
        [tool("fetch_page", url=STUDY_URL), verdict("unverifiable", [])], tools=tools
    )
    run = await ag.check(
        claim("A 2023 MIT study shows modern reactors never fail.", "a 2023 MIT study"),
        defence=f"The study is here: {STUDY_URL}.",
    )
    assert next(c.tool for c in run.calls if c.ok) == "fetch_page"


@pytest.mark.asyncio
async def test_providing_the_source_overturns_a_fabricated_source_refutation():
    tools = fake_toolbox(pages=[*PAGES, STUDY])
    mit = claim(
        "A 2023 MIT study shows modern reactors never fail.", "a 2023 MIT study"
    )
    fabricated = Verdict(
        claim_id="t2-c1", label=RMAJ, rationale="fabricated-source rule", confidence=1.0
    )
    assert by_source_rule(mit, fabricated)
    ag, _ = agent(
        [tool("fetch_page", url=STUDY_URL), verdict("unverifiable", [])], tools=tools
    )
    result = await recheck(ag, mit, fabricated, f"Here is the study: {STUDY_URL}")
    assert result.outcome == "overturned" and result.verdict.label is U
    assert "the source was found" in result.message


@pytest.mark.asyncio
async def test_a_named_source_still_missing_keeps_the_fabricated_source_refutation():
    mit = claim(
        "A 2023 MIT study shows modern reactors never fail.", "a 2023 MIT study"
    )
    fabricated = Verdict(claim_id="t2-c1", label=RMAJ, rationale="rule", confidence=1.0)
    ag, _ = agent([tool(query="MIT reactor study 2023"), verdict("unverifiable", [])])
    result = await recheck(ag, mit, fabricated, "It was a real MIT study, look it up.")
    assert result.outcome == "upheld" and result.verdict.label is RMAJ


@pytest.mark.asyncio
async def test_a_claim_that_wasnt_refuted_has_nothing_to_defend():
    ok = refuted().model_copy(update={"label": S})
    result = await recheck(agent([])[0], claim(), ok, "anything")
    assert result.outcome == "not_refuted" and result.run is None


def verifier_with(answers, checker=None):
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
    v = Verifier(
        LLMClaimExtractor(MockBackend([extracted])),
        checker or agent(answers, use_ledger=False, use_factchecks=False)[0],
    )
    return v


@pytest.mark.asyncio
async def test_feedback_after_a_turn():
    v = verifier_with([tool(), verdict("refuted_major")])
    await v.verify_turn(
        Turn(
            debate_id="d1",
            turn_id="t2",
            speaker="B",
            side=Side.CON,
            round=1,
            text=claim().text,
        )
    )
    [c] = v.feedback()
    assert c.speaker == "B" and c.text.startswith("Debater B said:")


@pytest.mark.asyncio
async def test_a_claim_can_be_defended_only_once():
    v = verifier_with([tool(), verdict(), tool(query="other words"), verdict()])
    first = await v.recheck(claim(), refuted(), "first defence")
    second = await v.recheck(claim(), refuted(), "second defence")
    assert first.outcome == "overturned" and second is first
    assert isinstance(v.checker, ClaimAgent)
    backend = v.checker.model.backend
    assert isinstance(backend, MockBackend)
    assert len(backend.calls) == 2  # the second never ran


@pytest.mark.asyncio
async def test_rechecking_needs_the_agent():
    v = verifier_with([], checker=FixedPipeline(MockBackend([]), fake_toolbox()))
    with pytest.raises(TypeError):
        await v.recheck(claim(), refuted(), "defence")

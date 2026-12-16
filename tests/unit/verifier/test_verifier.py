import json

import pytest

from arena.verifier import (
    AgentRun,
    ClaimAgent,
    LLMClaimExtractor,
    RegexClaimExtractor,
    Verifier,
    make_verifier,
)
from arena.verifier.fakes import fake_toolbox
from arena.verifier.llm import FaultyBackend, MockBackend
from arena.verifier.models import Claim, ClaimKind, Side, Turn, Verdict, VerdictLabel

TEXT = (
    "Germany shut down its last three nuclear reactors in April 2023, and its "
    "power-sector "
    "emissions rose that year. By 2035 renewables will supply most of Europe. "
    "Honestly, nuclear fans are living in the past."
)
SHUTDOWN = "Germany shut down its last three nuclear reactors on 15 April 2023."
SHUTDOWN_URL = "https://example.org/evidence/germany-nuclear-exit"
EMISSIONS = (
    "Germany's power-sector emissions fell in 2023 to their lowest level in decades, "
    "as coal use dropped."
)
EMISSIONS_URL = "https://example.org/evidence/germany-emissions-2023"


def turn(text: str = TEXT) -> Turn:
    return Turn(
        debate_id="d1", turn_id="t5", speaker="B", side=Side.CON, round=3, text=text
    )


def c(text, kind="factual", priority=1):
    return {"text": text, "kind": kind, "priority": priority, "named_source": None}


EXTRACTED = json.dumps(
    {
        "claims": [
            c("Germany shut down its last three nuclear reactors in April 2023."),
            c("Germany's power-sector emissions rose in 2023."),
            c("By 2035 renewables will supply most of Europe.", "prediction", 3),
            c("Nuclear fans are living in the past.", "opinion", 3),
        ]
    }
)


def tool(name="retrieve_evidence", query="Germany nuclear reactors shut down"):
    return json.dumps({"action": "tool", "tool": name, "args": {"query": query}})


def fetch(url):
    return json.dumps({"action": "tool", "tool": "fetch_page", "args": {"url": url}})


def verdict(label, quote, url):
    return json.dumps(
        {
            "action": "verdict",
            "label": label,
            "quotes": [quote],
            "urls": [url],
            "rationale": "The evidence says so.",
        }
    )


AGENT_ANSWERS = [
    tool(),
    verdict("supported", SHUTDOWN, SHUTDOWN_URL),  # claim 1
    tool(query="Germany power emissions 2023"),
    tool("web_search", "Germany power emissions 2023"),
    fetch(EMISSIONS_URL),
    verdict("refuted_major", EMISSIONS, EMISSIONS_URL),  # claim 2
]  # claim 3: none


def verifier(extractor_backend=None, agent_answers=AGENT_ANSWERS):
    agent_backend = MockBackend(list(agent_answers))
    extractor = LLMClaimExtractor(
        extractor_backend or MockBackend([EXTRACTED]), fallback=RegexClaimExtractor()
    )
    agent = ClaimAgent(
        agent_backend, fake_toolbox(), samples=1
    )  # votes: see test_voting.py
    return Verifier(extractor, agent), agent_backend


@pytest.mark.asyncio
async def test_one_verdict_per_claim_in_the_claims_order():
    v, _ = verifier()
    verdicts = await v.verify_turn(turn())
    assert [x.claim_id for x in verdicts] == ["t5-c1", "t5-c2", "t5-c3"]
    assert [x.label for x in verdicts] == [
        VerdictLabel.SUPPORTED,
        VerdictLabel.REFUTED_MAJOR,
        VerdictLabel.UNVERIFIABLE,
    ]
    assert [x.claim_id for x in verdicts] == [x.claim_id for x in v.last_claims]


@pytest.mark.asyncio
async def test_the_opinion_is_never_checked_and_the_prediction_costs_nothing():
    v, agent_backend = verifier()
    await v.verify_turn(turn())
    assert [x.kind for x in v.last_claims] == [
        ClaimKind.FACTUAL,
        ClaimKind.FACTUAL,
        ClaimKind.PREDICTION,
    ]
    assert len(agent_backend.calls) == 6  # 2 + 4 for the facts, none for the prediction
    assert v.last_runs[2].calls == []


@pytest.mark.asyncio
async def test_the_traces_are_kept():
    v, _ = verifier()
    await v.verify_turn(turn())
    lookups = [
        "ledger_lookup",
        "factcheck_lookup",
    ]  # nothing matched, so the search ran
    assert [[c.tool for c in run.calls] for run in v.last_runs] == [
        [*lookups, "retrieve_evidence"],
        [*lookups, "retrieve_evidence", "web_search", "fetch_page"],
        [],
    ]
    assert [run.route for run in v.last_runs] == ["search", "search", "prediction"]


@pytest.mark.asyncio
async def test_a_turn_without_claims_gives_no_verdicts():
    v, agent_backend = verifier(
        MockBackend(
            [
                json.dumps(
                    {
                        "claims": [
                            c("Nuclear fans are living in the past.", "opinion", 3)
                        ]
                    }
                )
            ]
        ),
        agent_answers=[],
    )
    assert (
        await v.verify_turn(turn("Honestly, nuclear fans are living in the past."))
        == []
    )
    assert agent_backend.calls == []


@pytest.mark.asyncio
async def test_an_empty_turn_gives_no_verdicts():
    v, _ = verifier(MockBackend([]), agent_answers=[])
    assert await v.verify_turn(turn("   ")) == []


@pytest.mark.asyncio
async def test_ctx_is_accepted():
    v, _ = verifier()
    assert len(await v.verify_turn(turn(), ctx={"debate_id": "d1", "round": 3})) == 3


@pytest.mark.asyncio
async def test_if_the_extractor_model_fails_the_baseline_claims_are_still_checked():
    v, _ = verifier(
        FaultyBackend("timeout"),
        agent_answers=[tool(), verdict("supported", SHUTDOWN, SHUTDOWN_URL)],
    )
    verdicts = await v.verify_turn(
        turn(
            "Germany shut down its last three nuclear reactors in April 2023. We "
            "should copy them."
        )
    )
    assert isinstance(v.extractor, LLMClaimExtractor) and v.extractor.used_fallback
    assert [x.label for x in verdicts] == [VerdictLabel.SUPPORTED]


@pytest.mark.asyncio
async def test_any_checker_fits():
    class AlwaysUnverifiable:
        async def check(self, claim: Claim) -> AgentRun:
            return AgentRun(
                Verdict(
                    claim_id=claim.claim_id,
                    label=VerdictLabel.UNVERIFIABLE,
                    rationale="test",
                    confidence=0.0,
                )
            )

    v = Verifier(LLMClaimExtractor(MockBackend([EXTRACTED])), AlwaysUnverifiable())
    assert [x.label for x in await v.verify_turn(turn())] == [
        VerdictLabel.UNVERIFIABLE
    ] * 3


@pytest.mark.asyncio
async def test_make_verifier_shares_one_model_between_extractor_and_agent():
    answers = iter([EXTRACTED, *AGENT_ANSWERS])
    backend = MockBackend(lambda messages: next(answers))
    v = make_verifier(backend, fake_toolbox(), max_calls=4, samples=1)
    verdicts = await v.verify_turn(turn())
    assert [x.label for x in verdicts][:2] == [
        VerdictLabel.SUPPORTED,
        VerdictLabel.REFUTED_MAJOR,
    ]
    assert isinstance(v.checker, ClaimAgent)
    assert len(backend.calls) == 7 and v.checker.max_calls == 4
    assert "claim extractor" in backend.calls[0][0]["content"]
    assert "verifier C" in backend.calls[1][0]["content"]

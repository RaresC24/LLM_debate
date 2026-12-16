import json

import pytest

from arena.verifier import ClaimAgent
from arena.verifier.agent import AgentRun
from arena.verifier.decompose import Decomposer, combine, looks_compound
from arena.verifier.fakes import LOCAL, PAGES, fake_toolbox
from arena.verifier.llm import FaultyBackend, MockBackend
from arena.verifier.models import Claim, ClaimKind, Verdict, VerdictLabel

S, U = VerdictLabel.SUPPORTED, VerdictLabel.UNVERIFIABLE
RMIN, RMAJ = VerdictLabel.REFUTED_MINOR, VerdictLabel.REFUTED_MAJOR
COMPOUND = (
    "Germany shut down its last three nuclear reactors in April 2023 while its "
    "power-sector emissions rose that year."
)
PARTS = [
    "Germany shut down its last three nuclear reactors in April 2023.",
    "Germany's power-sector emissions rose in 2023.",
]
SHUTDOWN = LOCAL[1]
EMISSIONS = (
    "Germany's power-sector emissions fell in 2023 to their lowest level in decades, "
    "as coal use dropped."
)


def claim(text: str = COMPOUND) -> Claim:
    return Claim(
        claim_id="t1-c1", turn_id="t1", text=text, kind=ClaimKind.FACTUAL, priority=1
    )


def split(*parts: str) -> str:
    return json.dumps({"parts": list(parts)})


@pytest.mark.parametrize(
    "text, expected",
    [
        (COMPOUND, True),
        ("Wind is cheap and solar is cheaper.", True),
        ("Prices rose; demand fell.", True),
        ("France gets 70% of its electricity from nuclear.", False),
        ("France's emissions are 10 times lower than Germany's.", False),
        ("Brandenburg relies on lignite.", False),  # "and" only inside a word
    ],
)
def test_looks_compound(text, expected):
    assert looks_compound(text) is expected


@pytest.mark.asyncio
async def test_a_compound_claim_is_split():
    backend = MockBackend([split(*PARTS)])
    assert await Decomposer(backend).split(claim()) == PARTS
    assert backend.calls[0][1]["content"] == f'Claim: "{COMPOUND}"\n/no_think'


@pytest.mark.asyncio
async def test_a_single_fact_is_not_sent_to_the_model():
    backend = MockBackend([])
    assert (
        await Decomposer(backend).split(claim(PARTS[0])) == [PARTS[0]]
        and backend.calls == []
    )


@pytest.mark.asyncio
async def test_the_model_may_say_it_is_one_fact():
    assert await Decomposer(MockBackend([split(COMPOUND)])).split(claim()) == [COMPOUND]


@pytest.mark.asyncio
async def test_a_part_the_claim_never_said_cancels_the_split():
    invented = split(PARTS[0], "Germany's coal plants were all closed in 2022.")
    assert await Decomposer(MockBackend([invented])).split(claim()) == [COMPOUND]


@pytest.mark.asyncio
async def test_if_the_model_fails_the_claim_stays_whole():
    assert await Decomposer(FaultyBackend("bad_json")).split(claim()) == [COMPOUND]


@pytest.mark.asyncio
async def test_at_most_three_parts():
    four = split(*(["Germany shut down its reactors."] * 2 + PARTS))
    assert await Decomposer(MockBackend([four] * 3)).split(claim()) == [COMPOUND]


def run(
    label: VerdictLabel, confidence: float = 1.0, quote: str = "q" * 25
) -> AgentRun:
    return AgentRun(
        Verdict(
            claim_id="x",
            label=label,
            quotes=[quote],
            urls=[f"https://{label}"],
            rationale=f"Part was {label.value}.",
            confidence=confidence,
        )
    )


@pytest.mark.parametrize(
    "labels, expected",
    [
        ([S, S], S),
        ([S, RMIN], RMIN),
        ([RMIN, RMAJ], RMAJ),
        ([S, U], U),
        ([U, RMAJ], RMAJ),
    ],
)
def test_the_worst_part_decides(labels, expected):
    assert combine(claim(), PARTS, [run(x) for x in labels]).label is expected


def test_combined_confidence_and_citations():
    supported = combine(claim(), PARTS, [run(S, 1.0, "a" * 25), run(S, 0.67, "b" * 25)])
    assert supported.confidence == 0.67  # every part had to hold
    assert supported.quotes == ["a" * 25, "b" * 25]
    refuted = combine(
        claim(), PARTS, [run(S, 1.0, "a" * 25), run(RMAJ, 0.67, "b" * 25)]
    )
    assert refuted.confidence == 0.67 and refuted.quotes == ["b" * 25]
    assert refuted.rationale.startswith(
        f'Checked in 2 parts ([1] "{PARTS[0]}": supported; [2] "{PARTS[1]}": '
        f"refuted_major)."
    )


# ---- inside the agent ----


def tool(name="retrieve_evidence", **args) -> str:
    return json.dumps({"action": "tool", "tool": name, "args": args})


def verdict(label: str, quote: str) -> str:
    return json.dumps(
        {
            "action": "verdict",
            "label": label,
            "quotes": [quote],
            "urls": [],
            "rationale": "The evidence says so.",
        }
    )


PART_ANSWERS = [
    split(*PARTS),
    tool(query="Germany nuclear reactors shut down"),
    verdict("supported", SHUTDOWN.quote),
    tool(query="Germany power emissions 2023"),
    tool("web_search", query="Germany power emissions 2023"),
    tool("fetch_page", url=PAGES[0].url),
    verdict("refuted_major", EMISSIONS),
]


@pytest.mark.asyncio
async def test_the_agent_checks_each_part_and_combines_them():
    agent = ClaimAgent(
        MockBackend(PART_ANSWERS), fake_toolbox(), samples=1, check_sources=False
    )
    result = await agent.check(claim())
    assert result.route == "split" and result.verdict.label is RMAJ
    assert [p.verdict.label for p in result.parts] == [S, RMAJ]
    assert [p.verdict.claim_id for p in result.parts] == ["t1-c1.1", "t1-c1.2"]
    assert result.verdict.claim_id == "t1-c1" and result.verdict.urls == [PAGES[0].url]
    assert [
        c.tool
        for c in result.calls
        if c.tool not in ("ledger_lookup", "factcheck_lookup")
    ] == ["retrieve_evidence", "retrieve_evidence", "web_search", "fetch_page"]


@pytest.mark.asyncio
async def test_the_parts_share_the_claims_tool_budget():
    agent = ClaimAgent(
        MockBackend(
            [split(*PARTS)] + [tool(query=f"Germany 2023 {n}") for n in range(10)]
        ),
        fake_toolbox(),
        samples=1,
        check_sources=False,
        use_ledger=False,
        use_factchecks=False,
    )
    result = await agent.check(claim())
    assert [len(p.calls) for p in result.parts] == [4, 4]  # 8 calls // 2 parts


@pytest.mark.asyncio
async def test_a_part_can_be_answered_by_the_ledger():
    ledger_part = "France gets 70% of its electricity from nuclear."
    text = (
        f"{ledger_part[:-1]} and Germany shut down its last three nuclear reactors in "
        "April 2023."
    )
    answers = [
        split(ledger_part, PARTS[0]),
        tool(query="Germany nuclear reactors shut down"),
        verdict("supported", SHUTDOWN.quote),
    ]
    result = await ClaimAgent(
        MockBackend(answers), fake_toolbox(), samples=1, check_sources=False
    ).check(claim(text))
    assert [p.route for p in result.parts] == ["ledger", "search"]
    assert result.verdict.label is RMIN  # the ledger said refuted_minor


@pytest.mark.asyncio
async def test_decomposition_can_be_switched_off():
    backend = MockBackend(
        [
            tool(query="Germany nuclear reactors shut down"),
            verdict("supported", SHUTDOWN.quote),
        ]
    )
    result = await ClaimAgent(
        backend, fake_toolbox(), samples=1, decompose=False, check_sources=False
    ).check(claim())
    assert result.route == "search" and result.parts == []

import json

import pytest
from pydantic import ValidationError

from arena.verifier import LLMClaimExtractor, Verifier
from arena.verifier.fakes import PAGES, fake_toolbox
from arena.verifier.fixed import FixedPipeline, VerdictAnswer
from arena.verifier.llm import FaultyBackend, MockBackend
from arena.verifier.models import Claim, ClaimKind, Side, Turn, VerdictLabel

SHUTDOWN = "Germany shut down its last three nuclear reactors on 15 April 2023."
SHUTDOWN_URL = "https://example.org/evidence/germany-nuclear-exit"
EMISSIONS = (
    "Germany's power-sector emissions fell in 2023 to their lowest level in decades, "
    "as coal use dropped."
)
EMISSIONS_URL = PAGES[0].url


def claim(
    text: str = "Germany shut down its last three nuclear reactors in April 2023.",
    kind: ClaimKind = ClaimKind.FACTUAL,
    source: str | None = None,
) -> Claim:
    return Claim(
        claim_id="t1-c1",
        turn_id="t1",
        text=text,
        kind=kind,
        priority=1,
        named_source=source,
    )


def answer(label: str = "supported", quotes=(SHUTDOWN,), urls=(SHUTDOWN_URL,)) -> str:
    return json.dumps(
        {
            "label": label,
            "quotes": list(quotes),
            "urls": list(urls),
            "rationale": "The evidence says so.",
        }
    )


def pipeline(answers, tools=None, **kw):
    backend = MockBackend(list(answers))
    return FixedPipeline(backend, tools or fake_toolbox(), **kw), backend


@pytest.mark.asyncio
async def test_local_search_then_one_verdict():
    fp, backend = pipeline([answer()])
    run = await fp.check(claim())
    assert run.verdict.label is VerdictLabel.SUPPORTED and run.verdict.confidence == 1.0
    assert run.verdict.quotes == [SHUTDOWN] and run.verdict.urls == [SHUTDOWN_URL]
    assert [c.tool for c in run.calls] == ["retrieve_evidence"]
    assert len(backend.calls) == 1


@pytest.mark.asyncio
async def test_the_query_is_the_claims_own_words():
    fp, _ = pipeline([answer()], k=2)
    run = await fp.check(claim())
    assert run.calls[0].args == {"query": claim().text, "k": 2}


@pytest.mark.asyncio
async def test_the_web_is_searched_only_when_the_local_search_finds_nothing():
    fp, _ = pipeline(
        [answer("refuted_major", [EMISSIONS], [EMISSIONS_URL])],
        tools=fake_toolbox(local=[]),
    )
    run = await fp.check(claim("Germany's power-sector emissions rose in 2023."))
    assert [c.tool for c in run.calls] == [
        "retrieve_evidence",
        "web_search",
        "fetch_page",
    ]
    assert run.calls[2].args == {"url": EMISSIONS_URL}  # the first result's page
    assert run.verdict.label is VerdictLabel.REFUTED_MAJOR


@pytest.mark.asyncio
async def test_unlike_the_agent_it_stops_at_unhelpful_local_results():
    # the local search finds passages that mention Germany and 2023 but not emissions,
    # so the pipeline never reaches the web passage that would refute the claim
    fp, _ = pipeline([answer("unverifiable", [], [])])
    run = await fp.check(claim("Germany's power-sector emissions rose in 2023."))
    assert [c.tool for c in run.calls] == ["retrieve_evidence"]
    assert run.evidence and all(e.source == "local" for e in run.evidence)
    assert run.verdict.label is VerdictLabel.UNVERIFIABLE


@pytest.mark.asyncio
async def test_no_evidence_at_all_means_no_model_call():
    fp, backend = pipeline([], tools=fake_toolbox(local=[], pages=[]))
    run = await fp.check(claim("Bananas cost twice as much in Peru as in 2010."))
    assert run.verdict.label is VerdictLabel.UNVERIFIABLE
    assert "No evidence" in run.verdict.rationale and len(run.calls) == 2
    assert backend.calls == []


@pytest.mark.asyncio
async def test_a_prediction_makes_no_call_at_all():
    fp, backend = pipeline([])
    run = await fp.check(
        claim("By 2040 nuclear will be the cheapest source.", ClaimKind.PREDICTION)
    )
    assert run.verdict.label is VerdictLabel.UNVERIFIABLE and run.calls == []
    assert backend.calls == []


@pytest.mark.asyncio
async def test_the_model_gets_the_claim_and_the_numbered_evidence():
    fp, backend = pipeline([answer()])
    await fp.check(claim(source="the IEA"))
    system, user = backend.calls[0]
    assert "Use only this evidence" in system["content"]
    assert user["content"].startswith('Claim: "Germany shut down')
    assert "The speaker cites: the IEA" in user["content"]
    assert f'[1] "{SHUTDOWN}"' in user["content"] and user["content"].endswith(
        "\n/no_think"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("think", [False, True])
async def test_the_thinking_toggle_reaches_the_backend(think):
    fp, backend = pipeline([answer()], think=think)
    await fp.check(claim())
    assert backend.options == [{"temperature": 0.0, "think": think}]
    assert backend.calls[0][1]["content"].endswith("/think" if think else "/no_think")


@pytest.mark.asyncio
async def test_an_invented_quote_gives_unverifiable():
    fp, _ = pipeline(
        [
            answer(
                quotes=["Germany's reactors closed in December 2022."],
                urls=["https://example-source.com/x"],
            )
        ]
    )
    run = await fp.check(claim())
    assert (
        run.verdict.label is VerdictLabel.UNVERIFIABLE and run.verdict.confidence == 0.0
    )
    assert "cited nothing the tools had returned" in run.verdict.rationale


@pytest.mark.asyncio
async def test_invented_citations_next_to_real_ones_are_dropped():
    fp, _ = pipeline(
        [
            answer(
                quotes=[SHUTDOWN, "Something invented here."],
                urls=[SHUTDOWN_URL, "https://made-up.org/x"],
            )
        ]
    )
    run = await fp.check(claim())
    assert run.verdict.quotes == [SHUTDOWN] and run.verdict.urls == [SHUTDOWN_URL]


@pytest.mark.asyncio
async def test_invalid_json_is_retried():
    fp, backend = pipeline(["I'd say it's true.", answer()])
    assert (await fp.check(claim())).verdict.label is VerdictLabel.SUPPORTED
    assert len(backend.calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", FaultyBackend.MODES)
async def test_a_broken_model_gives_unverifiable_not_a_crash(mode):
    run = await FixedPipeline(FaultyBackend(mode), fake_toolbox()).check(claim())
    assert (
        run.verdict.label is VerdictLabel.UNVERIFIABLE and run.verdict.confidence == 0.0
    )
    assert [c.tool for c in run.calls] == ["retrieve_evidence"]


@pytest.mark.parametrize(
    "bad",
    [
        {"label": "true", "rationale": "x"},
        {"label": "supported"},
        {"label": "supported", "rationale": "x", "confidence": 0.9},
    ],
)
def test_verdict_answer_rejects_bad_answers(bad):
    with pytest.raises(ValidationError):
        VerdictAnswer.model_validate(bad)


@pytest.mark.asyncio
async def test_it_plugs_into_verify_turn_like_the_agent():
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
        FixedPipeline(MockBackend([answer()]), fake_toolbox()),
    )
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

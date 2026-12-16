import json

import pytest
from pydantic import ValidationError

from arena.verifier import ClaimAgent
from arena.verifier.fakes import LOCAL, fake_toolbox
from arena.verifier.llm import FaultyBackend, MockBackend
from arena.verifier.models import Claim, ClaimKind, Verdict, VerdictLabel
from arena.verifier.voting import TEMPERATURE, SelfConsistency, VoteAnswer, majority

S, U = VerdictLabel.SUPPORTED, VerdictLabel.UNVERIFIABLE
RMIN, RMAJ = VerdictLabel.REFUTED_MINOR, VerdictLabel.REFUTED_MAJOR
SHUTDOWN = LOCAL[1]
CLAIM = Claim(
    claim_id="t1-c1",
    turn_id="t1",
    kind=ClaimKind.FACTUAL,
    priority=1,
    text="Germany shut down its last three nuclear reactors in April 2023.",
)


def voted(result):
    """A vote's result, which these tests expect to exist."""
    assert result is not None
    return result


def vote(label: str = "supported", quotes=(SHUTDOWN.quote,)) -> str:
    return json.dumps(
        {
            "reasoning": "The passage gives the same month and year.",
            "label": label,
            "quotes": list(quotes),
            "rationale": "The evidence says so.",
        }
    )


def first(label: VerdictLabel = S) -> Verdict:
    return Verdict(
        claim_id="t1-c1",
        label=label,
        quotes=[SHUTDOWN.quote],
        urls=[SHUTDOWN.url],
        rationale="The agent's own verdict.",
        confidence=1.0,
    )


@pytest.mark.parametrize(
    "labels, expected",
    [
        ([S, S, S], (S, 3)),
        ([S, S, RMAJ], (S, 2)),
        ([RMAJ, S, RMAJ], (RMAJ, 2)),
        ([S, RMAJ, RMIN], (U, 0)),  # no majority: nobody is refuted on a split vote
        ([S, U, RMAJ], (U, 1)),
        ([S, RMAJ], (U, 0)),  # one sample failed, the other two disagree
        ([RMAJ], (RMAJ, 1)),
    ],
)
def test_majority(labels, expected):
    assert majority(labels) == expected


@pytest.mark.asyncio
async def test_the_agents_verdict_is_the_first_of_three_samples():
    backend = MockBackend([vote(), vote()])
    verdict, labels = voted(
        await SelfConsistency(backend).vote(CLAIM, [SHUTDOWN], first())
    )
    assert labels == [S, S, S] and len(backend.calls) == 2  # 2 drawn, 1 given
    assert verdict.label is S and verdict.confidence == 1.0
    assert verdict.rationale.endswith("(3 of 3 samples agree.)")
    assert verdict.urls == [SHUTDOWN.url]


@pytest.mark.asyncio
async def test_two_of_three_gives_confidence_0_67():
    verdict, labels = voted(
        await SelfConsistency(MockBackend([vote("refuted_major"), vote()])).vote(
            CLAIM, [SHUTDOWN], first()
        )
    )
    assert labels == [S, RMAJ, S] and verdict.label is S and verdict.confidence == 0.67


@pytest.mark.asyncio
async def test_a_three_way_split_is_unverifiable():
    verdict, _ = voted(
        await SelfConsistency(
            MockBackend([vote("refuted_major"), vote("refuted_minor")])
        ).vote(CLAIM, [SHUTDOWN], first())
    )
    assert verdict.label is U and verdict.confidence == 0.0 and verdict.quotes == []
    assert (
        "The samples disagreed (supported, refuted_major, refuted_minor)"
        in verdict.rationale
    )


@pytest.mark.asyncio
async def test_samples_are_drawn_with_some_randomness():
    backend = MockBackend([vote(), vote()])
    await SelfConsistency(backend).vote(CLAIM, [SHUTDOWN], first())
    assert (
        [o["temperature"] for o in backend.options]
        == [TEMPERATURE, TEMPERATURE]
        == [0.7, 0.7]
    )


@pytest.mark.asyncio
async def test_without_a_first_verdict_all_samples_are_drawn():
    backend = MockBackend([vote(), vote(), vote()])
    _, labels = voted(await SelfConsistency(backend).vote(CLAIM, [SHUTDOWN]))
    assert len(labels) == 3 and len(backend.calls) == 3


@pytest.mark.asyncio
async def test_a_refutation_that_cites_nothing_counts_as_unsure():
    backend = MockBackend(
        [
            vote("refuted_major", ["An invented sentence about Germany."]),
            vote("refuted_major", []),
        ]
    )
    verdict, labels = voted(
        await SelfConsistency(backend).vote(CLAIM, [SHUTDOWN], first())
    )
    assert labels == [S, U, U] and verdict.label is U


def test_the_reasoning_comes_first_and_is_required():
    assert next(iter(VoteAnswer.model_json_schema()["properties"])) == "reasoning"
    with pytest.raises(ValidationError):
        VoteAnswer.model_validate({"label": "supported", "rationale": "x"})


@pytest.mark.asyncio
async def test_a_failed_sample_is_left_out():
    verdict, labels = voted(
        await SelfConsistency(FaultyBackend("bad_json")).vote(
            CLAIM, [SHUTDOWN], first()
        )
    )
    assert labels == [S] and verdict.label is S and verdict.confidence == 1.0


@pytest.mark.asyncio
async def test_no_sample_at_all_gives_none():
    assert (
        await SelfConsistency(FaultyBackend("timeout")).vote(CLAIM, [SHUTDOWN]) is None
    )


@pytest.mark.asyncio
async def test_the_samples_see_the_claim_and_each_passage_once():
    backend = MockBackend([vote(), vote()])
    await SelfConsistency(backend).vote(CLAIM, [SHUTDOWN, SHUTDOWN, LOCAL[0]], first())
    user = backend.calls[0][1]["content"]
    assert user.startswith(
        f'Claim: "{CLAIM.text}"\n\nEvidence:\n[1] "{SHUTDOWN.quote}"'
    )
    assert user.count(SHUTDOWN.quote) == 1 and "[2] " in user and "[3] " not in user


# ---- inside the agent ----


def agent_answers(*votes: str) -> list[str]:
    tool = json.dumps(
        {
            "action": "tool",
            "tool": "retrieve_evidence",
            "args": {"query": "Germany nuclear reactors shut down"},
        }
    )
    verdict = json.dumps(
        {
            "action": "verdict",
            "label": "supported",
            "quotes": [SHUTDOWN.quote],
            "urls": [SHUTDOWN.url],
            "rationale": "The passage says so.",
        }
    )
    return [tool, verdict, *votes]


@pytest.mark.asyncio
async def test_the_agent_votes_after_its_search():
    backend = MockBackend(agent_answers(vote(), vote("refuted_minor")))
    agent = ClaimAgent(
        backend,
        fake_toolbox(),
        use_ledger=False,
        use_factchecks=False,
        decompose=False,
        check_sources=False,
    )
    run = await agent.check(CLAIM)
    assert run.votes == [S, S, RMIN]
    assert run.verdict.label is S and run.verdict.confidence == 0.67
    assert len(backend.calls) == 4  # 2 for the search, 2 extra samples


@pytest.mark.asyncio
async def test_one_sample_means_no_vote():
    backend = MockBackend(agent_answers())
    run = await ClaimAgent(
        backend, fake_toolbox(), samples=1, use_ledger=False, use_factchecks=False
    ).check(CLAIM)
    assert run.votes == [] and run.verdict.confidence == 1.0 and len(backend.calls) == 2


@pytest.mark.asyncio
async def test_reused_verdicts_and_predictions_are_not_voted_on():
    backend = MockBackend([])
    agent = ClaimAgent(backend, fake_toolbox())
    ledger = await agent.check(
        CLAIM.model_copy(
            update={"text": "France gets 70% of its electricity from nuclear."}
        )
    )
    prediction = await agent.check(
        CLAIM.model_copy(
            update={
                "text": "By 2040 nuclear will be cheapest.",
                "kind": ClaimKind.PREDICTION,
            }
        )
    )
    assert ledger.votes == prediction.votes == [] and backend.calls == []

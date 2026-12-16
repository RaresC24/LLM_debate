import pytest

from arena.verifier import RegexClaimExtractor
from arena.verifier.baseline import (
    classify,
    has_proper_noun,
    named_source,
    split_sentences,
)
from arena.verifier.models import ClaimKind, Side, Turn

FACT, OPINION, PREDICTION = ClaimKind.FACTUAL, ClaimKind.OPINION, ClaimKind.PREDICTION


def turn(text: str) -> Turn:
    return Turn(
        debate_id="d1", turn_id="t1", speaker="A", side=Side.PRO, round=1, text=text
    )


def test_split_keeps_abbreviations_and_decimals_together():
    text = "The U.S. gets 18.2% of its power from nuclear. Dr. Smith agrees! Really?"
    assert split_sentences(text) == [
        "The U.S. gets 18.2% of its power from nuclear.",
        "Dr. Smith agrees!",
        "Really?",
    ]


def test_split_empty_text():
    assert split_sentences("   ") == []


@pytest.mark.parametrize(
    "sentence, kind, priority",
    [
        ("By 2040 nuclear will be the cheapest source.", PREDICTION, 3),
        ("Prices won't fall.", PREDICTION, 3),
        ("We should cut emissions by 50%.", OPINION, 3),  # a number, but it's advice
        ("France gets 70% of its electricity from nuclear.", FACT, 1),
        ("According to the IEA, solar is now the cheapest source.", FACT, 1),
        ("Frankly, nuclear power is a terrible idea.", OPINION, 3),
        ("Nuclear plants in Germany were shut down.", FACT, 2),
        ("This is the real problem.", OPINION, 3),
        (
            "Germany relies on coal.",
            OPINION,
            3,
        ),  # known limit: its only name is the first word
    ],
)
def test_classify(sentence, kind, priority):
    assert classify(sentence) == (kind, priority)


@pytest.mark.parametrize(
    "sentence, source",
    [
        ("According to the IEA, solar costs fell by 90%.", "the IEA"),
        ("according to Eurostat, prices rose.", "Eurostat"),
        ("A 2023 MIT study shows reactors are safe.", "A 2023 MIT study"),
        ("A recent Harvard report found the same.", "A recent Harvard report"),
        ("A study by the WHO found no link.", "A study by the WHO"),
        ("Prices rose last year.", None),
    ],
)
def test_named_source(sentence, source):
    assert named_source(sentence) == source


@pytest.mark.parametrize(
    "sentence, expected",
    [
        ("Plants in Germany burn coal.", True),
        ("Germany's plants burn coal.", False),  # the only name is the first word
        ("Honestly, I disagree.", False),  # "I" is not a name
        ("Nuclear power is safe.", False),
    ],
)
def test_has_proper_noun(sentence, expected):
    assert has_proper_noun(sentence) is expected


@pytest.mark.asyncio
async def test_end_to_end():
    claims = await RegexClaimExtractor().extract(
        turn(
            "Honestly, this is absurd. France gets 70% of its electricity from "
            "nuclear. "
            "By 2040 nuclear will be the cheapest source. Plants in Germany burn coal. "
            "We should copy France."
        )
    )
    assert [(c.text, c.kind, c.priority) for c in claims] == [
        ("France gets 70% of its electricity from nuclear.", FACT, 1),
        ("Plants in Germany burn coal.", FACT, 2),
        ("By 2040 nuclear will be the cheapest source.", PREDICTION, 3),
    ]
    assert [c.claim_id for c in claims] == ["t1-c1", "t1-c2", "t1-c3"]


@pytest.mark.asyncio
async def test_empty_turn_gives_no_claims():
    assert await RegexClaimExtractor().extract(turn("   ")) == []

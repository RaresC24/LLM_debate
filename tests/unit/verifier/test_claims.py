import logging

import pytest

from arena.verifier.claims import (
    RawClaim,
    clean_source,
    has_number,
    is_grounded,
    select_claims,
)
from arena.verifier.models import ClaimKind, Side, Turn

TURN_TEXT = (
    "According to the IEA, solar costs fell by 90% in the last decade. Nuclear plants "
    "take "
    "forever to build. Germany shut its last three reactors in April 2023. By 2035 "
    "renewables "
    "will supply most of Europe. Honestly, nuclear fans are living in the past."
)


def turn(text: str = TURN_TEXT) -> Turn:
    return Turn(
        debate_id="d1", turn_id="t3", speaker="B", side=Side.CON, round=2, text=text
    )


def raw(text: str, kind: str = "factual", priority: int = 2, source: str | None = None):
    return RawClaim(
        text=text, kind=ClaimKind(kind), priority=priority, named_source=source
    )


IEA = raw(
    "According to the IEA, solar costs fell by 90% in the last decade.",
    priority=1,
    source="the IEA",
)
SLOW = raw("Nuclear plants take a very long time to build.")
GERMANY = raw("Germany shut its last three reactors in April 2023.")
FUTURE = raw("By 2035 renewables will supply most of Europe.", "prediction", 3)
OPINION = raw("Nuclear fans are living in the past.", "opinion", 3)


def texts(claims) -> list[str]:
    return [c.text for c in claims]


def test_opinions_are_dropped():
    assert texts(select_claims([OPINION, SLOW], turn())) == [SLOW.text]


def test_facts_with_numbers_or_sources_first_predictions_last():
    claims = select_claims([FUTURE, SLOW, OPINION, GERMANY, IEA], turn())
    assert texts(claims) == [IEA.text, GERMANY.text, SLOW.text, FUTURE.text]
    assert [c.kind for c in claims] == [ClaimKind.FACTUAL] * 3 + [ClaimKind.PREDICTION]


@pytest.mark.parametrize(
    "claim, expected",
    [
        (
            raw(GERMANY.text, priority=3),
            1,
        ),  # has a number: 1, whatever the extractor said
        (raw(SLOW.text, priority=1), 2),  # plain fact: at least 2
        (
            raw(SLOW.text, priority=3),
            3,
        ),  # plain fact the extractor called minor: stays 3
        (FUTURE, 3),  # prediction: always 3, even with a number in it
    ],
)
def test_final_priority_follows_a_fixed_rule(claim, expected):
    assert select_claims([claim], turn())[0].priority == expected


def test_at_most_four_claims_with_ids_in_rank_order():
    text = (
        "Paris has 20 tram lines. Lyon has 7 tram lines. Nice has 3 tram lines. "
        "Lille has 2 tram lines. Rennes has 1 metro line."
    )
    claims = select_claims([raw(s) for s in text.split(". ")], turn(text))
    assert len(claims) == 4
    assert [c.claim_id for c in claims] == ["t3-c1", "t3-c2", "t3-c3", "t3-c4"]
    assert (
        len(select_claims([raw(s) for s in text.split(". ")], turn(text), max_claims=2))
        == 2
    )


def test_duplicates_are_dropped():
    copy = raw(
        "according to the IEA solar costs fell by 90% in the last decade", priority=1
    )
    assert texts(select_claims([IEA, copy], turn())) == [IEA.text]


def test_claim_fields_are_filled_in():
    claim = select_claims([IEA], turn())[0]
    assert (
        claim.turn_id == "t3" and claim.has_number and claim.named_source == "the IEA"
    )


def test_placeholder_source_does_not_count_as_a_source():
    vague = raw(SLOW.text, priority=3, source="N/A")
    claims = select_claims([vague, GERMANY], turn())
    assert texts(claims) == [GERMANY.text, SLOW.text]
    assert claims[1].named_source is None and claims[1].priority == 3


@pytest.mark.parametrize(
    "given, expected",
    [
        ("the IEA", "the IEA"),
        ("  a 2023 MIT study ", "a 2023 MIT study"),
        (None, None),
        ("", None),
        ("   ", None),
        ("N/A", None),
        ("none", None),
    ],
)
def test_clean_source(given, expected):
    assert clean_source(given) == expected


def test_nothing_in_nothing_out():
    assert select_claims([], turn()) == []


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Solar costs fell by 90%.", True),
        ("in April 2023", True),
        ("Germany shut its last three reactors", True),
        ("costs doubled", True),
        ("costs halved", True),
        ("ninety percent of plants", True),
        ("a few reactors", False),
        ("Nuclear plants take forever to build.", False),
    ],
)
def test_has_number(text, expected):
    assert has_number(text) is expected


@pytest.mark.parametrize(
    "claim, ok",
    [
        ("Germany's last three reactors were shut in April 2023.", True),  # reworded
        (
            "Germany shut its last 3 reactors in April 2023.",
            True,
        ),  # "three" written as 3
        (
            "Germany shut its last three reactors in May 2022.",
            False,
        ),  # a number changed
        ("Wind turbines kill millions of birds.", False),  # never said
        ("It is.", False),  # no content words
    ],
)
def test_is_grounded(claim, ok):
    assert is_grounded(claim, TURN_TEXT) is ok


QUARTER = "Iceland gets a quarter of its power from renewables."


@pytest.mark.parametrize(
    "claim, turn, ok",
    [
        ("Iceland gets 25% of its power from renewables.", QUARTER, True),
        (
            "Emissions fell by 50% since 2015.",
            "Emissions have halved since 2015.",
            True,
        ),
        (
            "Hydropower makes 10% of Norway's power.",
            "Hydropower makes a tenth of Norway's power.",
            True,
        ),
        (
            "Iceland gets 30% of its power from renewables.",
            QUARTER,
            False,
        ),  # a changed number
    ],
)
def test_fractions_in_words_ground_percentages(claim, turn, ok):
    assert is_grounded(claim, turn) is ok


def test_claims_not_in_the_turn_are_dropped_and_logged(caplog):
    invented = raw("Solar panels now cost less than $100 each.")
    changed = raw("Germany shut its last five reactors in April 2023.")
    with caplog.at_level(logging.WARNING):
        claims = select_claims([invented, changed, GERMANY], turn())
    assert texts(claims) == [GERMANY.text]
    assert caplog.text.count("dropped ungrounded claim") == 2

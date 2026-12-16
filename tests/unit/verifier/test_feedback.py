from arena.verifier.feedback import MAX_QUOTE_CHARS, correction, corrections
from arena.verifier.models import Claim, ClaimKind, Side, Turn, Verdict, VerdictLabel

TURN = Turn(
    debate_id="d1",
    turn_id="t2",
    speaker="B",
    side=Side.CON,
    round=1,
    text="Germany's power-sector emissions rose in 2023.",
)
EMISSIONS = (
    "Germany's power-sector emissions fell in 2023 to their lowest level in decades, "
    "as "
    "coal use dropped."
)
URL = "https://example.org/evidence/germany-emissions-2023"


def claim(
    text="Germany's power-sector emissions rose in 2023.", source=None, cid="t2-c1"
):
    return Claim(
        claim_id=cid,
        turn_id="t2",
        text=text,
        kind=ClaimKind.FACTUAL,
        priority=1,
        named_source=source,
    )


def verdict(label, quotes=(EMISSIONS,), urls=(URL,), cid="t2-c1"):
    return Verdict(
        claim_id=cid,
        label=label,
        quotes=list(quotes),
        urls=list(urls),
        rationale="x",
        confidence=1.0,
    )


def test_a_refuted_claim_gets_a_correction_with_its_evidence():
    c = correction(TURN, claim(), verdict(VerdictLabel.REFUTED_MAJOR))
    assert c is not None
    assert (
        c.claim_id == "t2-c1"
        and c.speaker == "B"
        and c.label is VerdictLabel.REFUTED_MAJOR
    )
    assert c.text == (
        'Debater B said: "Germany\'s power-sector emissions rose in 2023." This is '
        "wrong. The "
        f'evidence says: "{EMISSIONS}" ({URL}). Debater B must retract it (half the '
        f"penalty) or "
        "defend it once with new evidence."
    )


def test_a_minor_refutation_says_partly_wrong():
    minor = correction(TURN, claim(), verdict(VerdictLabel.REFUTED_MINOR))
    assert minor is not None
    assert "This is partly wrong." in minor.text


def test_supported_and_unverifiable_claims_need_no_correction():
    assert correction(TURN, claim(), verdict(VerdictLabel.SUPPORTED)) is None
    assert correction(TURN, claim(), verdict(VerdictLabel.UNVERIFIABLE, [], [])) is None


def test_a_fabricated_source_asks_for_the_source():
    c = correction(
        TURN,
        claim("A 2023 MIT study shows reactors never fail.", "a 2023 MIT study"),
        verdict(VerdictLabel.REFUTED_MAJOR, [], []),
    )
    assert c is not None
    assert 'No trace of "a 2023 MIT study" could be found' in c.text
    assert c.text.endswith("Debater B must retract it or provide the source.")


def test_a_long_quote_is_shortened():
    long = "x" * (MAX_QUOTE_CHARS + 50)
    c = correction(TURN, claim(), verdict(VerdictLabel.REFUTED_MAJOR, [long]))
    assert c is not None
    assert f'"{"x" * (MAX_QUOTE_CHARS - 1)}…"' in c.text


def test_corrections_for_a_turn_keep_only_the_refuted_ones():
    claims = [claim(cid="t2-c1"), claim("France gets 65%.", cid="t2-c2")]
    verdicts = [
        verdict(VerdictLabel.SUPPORTED, cid="t2-c1"),
        verdict(VerdictLabel.REFUTED_MINOR, cid="t2-c2"),
    ]
    assert [c.claim_id for c in corrections(TURN, claims, verdicts)] == ["t2-c2"]

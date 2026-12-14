"""Tests for the score, with the numbers from the team plan."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "arena" / "debate"))

from players import Claim  # noqa: E402
from scoring import penalty, result  # noqa: E402

NO_INSULTS = {"PRO": 0, "CON": 0}


def claim(label, status, side="PRO"):
    return Claim(id="c1", turn=0, side=side, text="x", label=label, status=status)


@pytest.mark.parametrize("label, status, points", [
    ("Refuted-minor", "upheld", 1), ("Refuted-major", "upheld", 3),
    ("Refuted-minor", "retracted", 0.5), ("Refuted-major", "retracted", 1.5),
    ("Refuted-minor", "overturned", 0), ("Refuted-major", "overturned", 0),
    ("Supported", "final", 0), ("Unverifiable", "final", 0)])
def test_penalty_points(label, status, points):
    assert penalty(claim(label, status)) == points


def test_final_score_is_60_percent_judge_and_40_percent_facts():
    scores = result({"PRO": 80, "CON": 70}, [claim("Refuted-major", "upheld")], NO_INSULTS)
    assert scores["facts"] == {"PRO": 70, "CON": 100}
    assert scores["final"] == {"PRO": 76, "CON": 82}  # 48 + 28 and 42 + 40
    assert scores["winner"] == "CON"  # PRO argued better, but the facts changed the winner


def test_insults_cost_points():
    assert result(None, [], {"PRO": 2, "CON": 0})["facts"] == {"PRO": 80, "CON": 100}


def test_fact_score_is_never_below_zero():
    assert result(None, [claim("Refuted-major", "upheld")] * 5, {"PRO": 1, "CON": 0})["facts"]["PRO"] == 0


def test_tie():
    assert result({"PRO": 50, "CON": 50}, [], NO_INSULTS)["winner"] == "tie"


def test_without_a_judge_nobody_wins():
    scores = result(None, [], NO_INSULTS)
    assert scores["final"] is None and scores["winner"] == "not judged yet"

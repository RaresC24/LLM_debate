"""Tests for the host. They use pretend players, so no AI model is needed.

Run with: python -m pytest tests
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "arena" / "debate"))

from host import Host  # noqa: E402
from players import Turn  # noqa: E402


class PretendPlayer:
    """Says a numbered sentence. Can be told to crash on one speech."""

    def __init__(self, side):
        self.side = side
        self.spoken = 0
        self.crash_at = None

    def speak(self, motion, kind, history):
        if len(history) == self.crash_at:
            raise ConnectionError("LM Studio stopped")
        self.spoken += 1
        return Turn(side=self.side, kind=kind, text=f"speech {len(history)}")


@pytest.fixture
def players():
    return {"PRO": PretendPlayer("PRO"), "CON": PretendPlayer("CON")}


def last(states):
    return list(states)[-1]


def test_players_take_turns_in_the_right_order(players, tmp_path):
    turns = last(Host(players, save_file=tmp_path / "s.sqlite").run("motion", rounds=3))["turns"]
    assert [turn["side"] for turn in turns] == ["PRO", "CON"] * 4
    assert [turn["kind"] for turn in turns] == ["opening"] * 2 + ["rebuttal"] * 4 + ["closing"] * 2


def test_one_round_has_no_rebuttals(players, tmp_path):
    turns = last(Host(players, save_file=tmp_path / "s.sqlite").run("motion", rounds=1))["turns"]
    assert [turn["kind"] for turn in turns] == ["opening"] * 2 + ["closing"] * 2


def test_every_speech_is_checked_and_the_judge_sees_them_all(players, tmp_path):
    host = Host(players, check=lambda motion, turn: [{"claim": turn.text}],
                judge=lambda motion, turns: {"winner": f"{len(turns)} speeches"}, save_file=tmp_path / "s.sqlite")
    state = last(host.run("motion", rounds=2))
    assert [claim["claim"] for claim in state["claims"]] == [f"speech {n}" for n in range(6)]
    assert state["verdict"] == {"winner": "6 speeches"}


def test_a_crashed_debate_continues_where_it_stopped(players, tmp_path):
    players["PRO"].crash_at = 4
    with pytest.raises(ConnectionError):
        list(Host(players, save_file=tmp_path / "s.sqlite").run("motion", rounds=3))
    players["PRO"].crash_at = None

    turns = last(Host(players, save_file=tmp_path / "s.sqlite").run("motion", rounds=3))["turns"]
    assert [turn["text"] for turn in turns] == [f"speech {n}" for n in range(8)]
    assert players["PRO"].spoken + players["CON"].spoken == 8  # no speech was made twice


def test_a_finished_debate_is_shown_again_unless_new(players, tmp_path):
    host = Host(players, save_file=tmp_path / "s.sqlite")
    first = last(host.run("motion", rounds=1))
    assert last(host.run("motion", rounds=1)) == first
    assert players["PRO"].spoken == 2
    list(host.run("motion", rounds=1, new=True))
    assert players["PRO"].spoken == 4


def test_different_motions_are_saved_separately(players, tmp_path):
    host = Host(players, save_file=tmp_path / "s.sqlite")
    list(host.run("first motion", rounds=1))
    assert last(host.run("second motion", rounds=1))["motion"] == "second motion"
    assert players["PRO"].spoken == 4


def test_zero_rounds_is_refused(players, tmp_path):
    with pytest.raises(ValueError):
        list(Host(players, save_file=tmp_path / "s.sqlite").run("motion", rounds=0))

"""Tests for the debate. They use pretend players, so no AI model is needed.

Run with: python -m pytest tests
"""

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "arena" / "debate"))

from host import Host  # noqa: E402
from memory import build_context  # noqa: E402
from players import Answer, Claim, Speech, Turn  # noqa: E402


class PretendPlayer:
    """Says a numbered sentence and always gives the same answer. Can be told to crash on one speech."""

    def __init__(self, side):
        self.side = side
        self.contexts = []
        self.answered = []
        self.reply = Answer(thinking="", action="retract", defence="")
        self.crash_at = None

    def speak(self, motion, kind, context):
        if len(self.contexts) == self.crash_at:
            raise ConnectionError("LM Studio stopped")
        self.contexts.append(context)
        return Turn(side=self.side, kind=kind, text=f"{self.side} speech {len(self.contexts)}")

    def answer(self, motion, claim):
        self.answered.append(claim.id)
        return self.reply


class PretendChecker:
    """Says that every speech is false, and accepts only the defence "good"."""

    def check(self, motion, turn):
        return [{"text": turn.text, "label": "Refuted-minor", "reason": "wrong."}]

    def recheck(self, motion, claim, defence):
        return defence == "good"


@pytest.fixture
def players():
    return {"PRO": PretendPlayer("PRO"), "CON": PretendPlayer("CON")}


@pytest.fixture
def make_host(players, tmp_path):
    def make(**parts):
        return Host(players, summarise=lambda motion, summary, turn: f"{summary}[{turn.text}]",
                    save_file=tmp_path / "saves.sqlite", **parts)
    return make


def last(states):
    return list(states)[-1]


# ---- Order and saving

def test_players_take_turns_in_the_right_order(make_host):
    turns = last(make_host().run("motion", rounds=3))["turns"]
    assert [turn["side"] for turn in turns] == ["PRO", "CON"] * 3
    assert [turn["kind"] for turn in turns] == ["opening"] * 2 + ["rebuttal"] * 4


def test_the_judge_sees_every_speech(make_host):
    host = make_host(judge=lambda motion, turns: {"PRO": len(turns), "CON": 0})
    assert last(host.run("motion", rounds=2))["result"]["judge"]["PRO"] == 4


def test_a_crashed_debate_continues_where_it_stopped(make_host, players):
    players["PRO"].crash_at = 2
    with pytest.raises(ConnectionError):
        list(make_host(checker=PretendChecker()).run("motion", rounds=3))
    players["PRO"].crash_at = None

    state = last(make_host(checker=PretendChecker()).run("motion", rounds=3))
    assert len(state["turns"]) == 6
    assert len(players["PRO"].contexts) == len(players["CON"].contexts) == 3  # no speech was made twice
    assert players["PRO"].answered == ["c1", "c3", "c5"]  # and no claim was answered twice


def test_a_finished_debate_is_shown_again_unless_new(make_host, players):
    first = last(make_host().run("motion", rounds=1))
    assert last(make_host().run("motion", rounds=1)) == first
    assert len(players["PRO"].contexts) == 1
    list(make_host().run("motion", rounds=1, new=True))
    assert len(players["PRO"].contexts) == 2


def test_different_motions_and_checkers_are_saved_separately(make_host, players):
    list(make_host().run("first", rounds=1))
    list(make_host().run("second", rounds=1))
    list(make_host(checker=PretendChecker()).run("first", rounds=1))
    assert len(players["PRO"].contexts) == 3


def test_a_recording_has_every_step_even_after_a_crash(make_host, players):
    players["CON"].crash_at = 0
    with pytest.raises(ConnectionError):
        list(make_host().run("motion", rounds=1))
    players["CON"].crash_at = None
    final = last(make_host().run("motion", rounds=1))
    recording = make_host().recording("motion", rounds=1)
    assert [step["step"] for step in final["steps"]] == ["answer", "speak", "check", "remember"] * 2 + ["answer", "judge"]
    assert [len(state["steps"]) for state in recording] == list(range(11))
    assert recording[-1] == final


def test_zero_rounds_is_refused(make_host):
    with pytest.raises(ValueError):
        list(make_host().run("motion", rounds=0))


# ---- Memory

def test_a_player_sees_the_summary_and_only_the_last_speech(make_host, players):
    list(make_host().run("motion", rounds=2))
    assert players["PRO"].contexts[0] == "Nobody has spoken yet."
    assert "[PRO speech 1][CON speech 1]" in players["PRO"].contexts[1]
    assert players["PRO"].contexts[1].endswith("YOUR OPPONENT just said:\nCON speech 1")


def test_both_players_see_refuted_claims_but_not_the_others():
    def claim(label, status):
        return Claim(id="c1", turn=0, side="PRO", text=f"{label} fact", label=label, reason="Because.", status=status)

    claims = [claim("Refuted-major", "retracted"), claim("Supported", "final")]
    turns = [Turn(side="PRO", kind="opening", text="hello")]
    assert 'YOUR OPPONENT said: "Refuted-major fact"' in build_context("CON", "", turns, claims)
    assert 'YOU said: "Refuted-major fact"' in build_context("PRO", "", turns, claims)
    assert "Supported fact" not in build_context("CON", "", turns, claims)


# ---- The "you lied" rule

@pytest.mark.parametrize("action, defence, status", [
    ("retract", "", "retracted"), ("defend", "good", "overturned"), ("defend", "bad", "upheld")])
def test_every_refuted_claim_is_answered_exactly_once(make_host, players, action, defence, status):
    for player in players.values():
        player.reply = Answer(thinking="", action=action, defence=defence)
    claims = last(make_host(checker=PretendChecker()).run("motion", rounds=2))["claims"]
    assert [claim["status"] for claim in claims] == [status] * 4
    assert [claim["turn"] for claim in claims] == [0, 1, 2, 3]
    assert players["PRO"].answered == ["c1", "c3"] and players["CON"].answered == ["c2", "c4"]


def test_claims_that_are_not_refuted_need_no_answer(make_host, players):
    checker = PretendChecker()
    checker.check = lambda motion, turn: [{"text": "x", "label": "Supported"}]
    claims = last(make_host(checker=checker).run("motion", rounds=1))["claims"]
    assert [claim["status"] for claim in claims] == ["final"] * 2
    assert players["PRO"].answered == []


def test_bad_replies_are_refused():
    for bad in ("", "word " * 251):
        with pytest.raises(ValidationError):
            Speech(speech=bad)
    with pytest.raises(ValidationError):
        Answer(thinking="", action="defend", defence=" ")


# ---- Claims and insults reach the score

def test_claims_and_insults_lower_the_score(make_host, players):
    # Each side: one minor claim taken back (-5). PRO also insults (-10).
    host = make_host(checker=PretendChecker(), insult_check=lambda text: text.startswith("PRO"),
                     judge=lambda motion, turns: {"PRO": 70, "CON": 70})
    result = last(host.run("motion", rounds=1))["result"]
    assert result["facts"] == {"PRO": 85, "CON": 95}
    assert result["final"] == {"PRO": 76, "CON": 80}
    assert result["winner"] == "CON"

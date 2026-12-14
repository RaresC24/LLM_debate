"""Tests for the demo page. They use pretend players, so no AI model is needed."""

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "arena" / "debate"))

import host  # noqa: E402
import players  # noqa: E402
from checkers import FakeChecker, fake_insult_check, fake_judge  # noqa: E402


class PretendPlayer:
    def __init__(self, side):
        self.side = side

    def speak(self, motion, kind, context):
        return players.Turn(side=self.side, kind=kind, text=f"A study says {self.side} costs $5 and $6.")

    def answer(self, motion, claim):
        return players.Answer(thinking="", action="retract", defence="")


def page_text(page):
    return " ".join(item.value for kind in ("markdown", "success", "warning", "error", "info") for item in page.get(kind))


@pytest.fixture
def page():
    page = AppTest.from_file(str(PROJECT / "app" / "demo.py"), default_timeout=60).run()
    assert not page.exception
    return page


def test_replay_of_the_backup_debate_ends_with_a_result(page):
    page.sidebar.slider[0].set_value(0)
    page.sidebar.button[0].click().run()
    assert not page.exception
    assert "fake" in page_text(page) and page.success


def test_live_debate_shows_speeches_claims_and_winner(page, monkeypatch, tmp_path):
    pair = {"PRO": PretendPlayer("PRO"), "CON": PretendPlayer("CON")}
    monkeypatch.setattr(host, "make_host", lambda fake: host.Host(
        pair, FakeChecker(), fake_insult_check, fake_judge,
        summarise=lambda *_: "notes", save_file=tmp_path / "saves.sqlite"))
    monkeypatch.setattr(Path, "write_text", lambda self, text, **_: len(text))  # do not leave a recording behind
    page.sidebar.radio[0].set_value("Run a live debate").run()
    page.sidebar.button[0].click().run()
    assert not page.exception
    text = page_text(page)
    assert "The debate stopped" not in text
    assert "A study says PRO costs \\$5" in text and "Refuted-major" in text and "taken back" in text
    assert "It's a tie!" in text


def test_a_problem_is_shown_on_the_page(page, monkeypatch):
    class Broken:
        def run(self, *_):
            raise ConnectionError("no connection")

    monkeypatch.setattr(host, "make_host", lambda fake: Broken())
    page.sidebar.radio[0].set_value("Run a live debate").run()
    page.sidebar.button[0].click().run()
    assert not page.exception
    assert "no connection" in page_text(page)

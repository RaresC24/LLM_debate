from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from streamlit.testing.v1 import AppTest

from arena.debate.checkers import FakeFactChecker, FakeInsultChecker, FakeJudge
from arena.debate.models import Side
from tests.unit.debate.pretend import PretendPlayer, build_host

DEMO_PATH = Path(__file__).resolve().parents[3] / "app" / "demo.py"
BUILD_DEBATE_HOST_PATH = "arena.app_context.AppContext.build_debate_host"


def read_page_text(page: AppTest) -> str:
    return " ".join(
        str(getattr(item, "value", ""))
        for kind in ("markdown", "success", "warning", "error", "info")
        for item in page.get(kind)
    )


def start_live_debate(page: AppTest) -> None:
    page.sidebar.radio[0].set_value("Run a live debate").run()
    page.sidebar.button[0].click().run()
    assert not page.exception


class TestDemoPage:
    @pytest.fixture
    def page(self) -> AppTest:
        page = AppTest.from_file(str(DEMO_PATH), default_timeout=60).run()
        assert not page.exception
        return page

    @pytest.fixture
    def build_debate_host_mock(self) -> Iterator[MagicMock]:
        with patch(BUILD_DEBATE_HOST_PATH) as build_debate_host_mock:
            yield build_debate_host_mock

    def test_replay_of_the_backup_debate_ends_with_a_result(
        self, page: AppTest
    ) -> None:
        page.sidebar.slider[0].set_value(0)
        page.sidebar.button[0].click().run()

        assert not page.exception
        assert page.success
        assert "fake" in read_page_text(page)

    def test_live_debate_shows_speeches_claims_and_winner(
        self, page: AppTest, build_debate_host_mock: MagicMock, tmp_path: Path
    ) -> None:
        players: dict[Side, PretendPlayer] = {
            "PRO": PretendPlayer("PRO", "says a study costs $5 and"),
            "CON": PretendPlayer("CON", "says a study costs $5 and"),
        }
        build_debate_host_mock.return_value = build_host(
            players,
            tmp_path / "debates.sqlite",
            FakeFactChecker(),
            FakeInsultChecker(),
            FakeJudge(),
        )

        # Don't leave a recording behind.
        with patch.object(Path, "write_text"):
            start_live_debate(page)

        page_text = read_page_text(page)
        assert "The debate stopped" not in page_text
        assert "PRO says a study costs \\$5" in page_text
        assert "Refuted-major" in page_text
        assert "taken back" in page_text
        assert "It's a tie!" in page_text

    def test_a_problem_is_shown_on_the_page(
        self, page: AppTest, build_debate_host_mock: MagicMock
    ) -> None:
        build_debate_host_mock.side_effect = ConnectionError("no connection")

        start_live_debate(page)

        assert "no connection" in read_page_text(page)

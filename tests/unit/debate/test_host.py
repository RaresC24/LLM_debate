from pathlib import Path
from typing import Literal

import pytest

from arena.debate.host import DebateHost, DebateState
from arena.debate.memory import TrimmingMemory
from arena.debate.models import AnswerReplyModel, ClaimStatus, Side
from tests.unit.debate.pretend import (
    PretendChecker,
    PretendInsultChecker,
    PretendJudge,
    PretendPlayer,
    build_host,
)

MOTION = "motion"


async def run_to_end(
    host: DebateHost, motion: str = MOTION, rounds: int = 1, new: bool = False
) -> DebateState:
    return [state async for state in host.run(motion, rounds, new=new)][-1]


class TestDebateHost:
    @pytest.fixture
    def players(self) -> dict[Side, PretendPlayer]:
        return {"PRO": PretendPlayer("PRO"), "CON": PretendPlayer("CON")}

    @pytest.fixture
    def save_file(self, tmp_path: Path) -> Path:
        return tmp_path / "debates.sqlite"

    @pytest.mark.asyncio
    async def test_players_take_turns_in_the_right_order(
        self, players: dict[Side, PretendPlayer], save_file: Path
    ) -> None:
        state = await run_to_end(build_host(players, save_file), rounds=3)

        assert [turn["side"] for turn in state["turns"]] == ["PRO", "CON"] * 3
        assert [turn["kind"] for turn in state["turns"]] == (
            ["opening"] * 2 + ["rebuttal"] * 4
        )

    @pytest.mark.asyncio
    async def test_the_judge_sees_every_speech(
        self, players: dict[Side, PretendPlayer], save_file: Path
    ) -> None:
        host = build_host(players, save_file, judge=PretendJudge())

        state = await run_to_end(host, rounds=2)

        assert state["result"]["judge"] == {"PRO": 40, "CON": 40}
        assert state["result"]["summary"] == "0 claims, winner tie"

    @pytest.mark.asyncio
    async def test_a_crashed_debate_continues_where_it_stopped(
        self, players: dict[Side, PretendPlayer], save_file: Path
    ) -> None:
        players["PRO"].crash_at = 2
        with pytest.raises(ConnectionError):
            await run_to_end(build_host(players, save_file, PretendChecker()), rounds=3)
        players["PRO"].crash_at = None

        state = await run_to_end(
            build_host(players, save_file, PretendChecker()), rounds=3
        )

        assert len(state["turns"]) == 6
        # No speech was made twice, and no claim was answered twice.
        assert len(players["PRO"].contexts) == len(players["CON"].contexts) == 3
        assert players["PRO"].answered == ["c1", "c3", "c5"]

    @pytest.mark.asyncio
    async def test_a_finished_debate_is_shown_again_unless_new(
        self, players: dict[Side, PretendPlayer], save_file: Path
    ) -> None:
        first_state = await run_to_end(build_host(players, save_file))

        assert await run_to_end(build_host(players, save_file)) == first_state
        assert len(players["PRO"].contexts) == 1
        await run_to_end(build_host(players, save_file), new=True)
        assert len(players["PRO"].contexts) == 2

    @pytest.mark.asyncio
    async def test_different_motions_and_checkers_are_saved_separately(
        self, players: dict[Side, PretendPlayer], save_file: Path
    ) -> None:
        await run_to_end(build_host(players, save_file), motion="first")
        await run_to_end(build_host(players, save_file), motion="second")
        await run_to_end(
            build_host(players, save_file, PretendChecker()), motion="first"
        )

        assert len(players["PRO"].contexts) == 3

    @pytest.mark.asyncio
    async def test_different_run_labels_are_saved_separately(
        self, players: dict[Side, PretendPlayer], save_file: Path
    ) -> None:
        await run_to_end(build_host(players, save_file, run_label="seed1"))
        await run_to_end(build_host(players, save_file, run_label="seed2"))
        await run_to_end(build_host(players, save_file, run_label="seed1"))

        assert len(players["PRO"].contexts) == 2

    @pytest.mark.asyncio
    async def test_a_recording_has_every_step_even_after_a_crash(
        self, players: dict[Side, PretendPlayer], save_file: Path
    ) -> None:
        players["CON"].crash_at = 0
        with pytest.raises(ConnectionError):
            await run_to_end(build_host(players, save_file))
        players["CON"].crash_at = None
        final_state = await run_to_end(build_host(players, save_file))

        recording = await build_host(players, save_file).load_recording(MOTION, 1)

        assert [step["step"] for step in final_state["steps"]] == (
            ["answer", "speak", "check", "remember"] * 2 + ["answer", "judge"]
        )
        assert [len(state["steps"]) for state in recording] == list(range(11))
        assert recording[-1] == final_state

    @pytest.mark.asyncio
    async def test_zero_rounds_is_refused(
        self, players: dict[Side, PretendPlayer], save_file: Path
    ) -> None:
        with pytest.raises(ValueError, match="at least 1 round"):
            await run_to_end(build_host(players, save_file), rounds=0)

    @pytest.mark.asyncio
    async def test_a_player_sees_the_summary_and_only_the_last_speech(
        self, players: dict[Side, PretendPlayer], save_file: Path
    ) -> None:
        await run_to_end(build_host(players, save_file), rounds=2)

        first_context, second_context = players["PRO"].contexts
        assert first_context == "Nobody has spoken yet."
        assert "[PRO speech 1][CON speech 1]" in second_context
        assert second_context.endswith("YOUR OPPONENT just said:\nCON speech 1")

    @pytest.mark.asyncio
    async def test_with_trimming_a_player_sees_only_the_last_two_speeches(
        self, players: dict[Side, PretendPlayer], save_file: Path
    ) -> None:
        await run_to_end(build_host(players, save_file))
        # Another memory is another debate, so the saved one isn't continued.
        host = build_host(players, save_file, memory=TrimmingMemory())

        await run_to_end(host, rounds=3)

        assert players["PRO"].contexts[-1] == (
            "YOU said:\nPRO speech 3\n\nYOUR OPPONENT said:\nCON speech 3"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("action", "defence", "status"),
        [
            ("retract", "", "retracted"),
            ("defend", "good", "overturned"),
            ("defend", "bad", "upheld"),
        ],
    )
    async def test_every_refuted_claim_is_answered_exactly_once(
        self,
        players: dict[Side, PretendPlayer],
        save_file: Path,
        action: Literal["retract", "defend"],
        defence: str,
        status: ClaimStatus,
    ) -> None:
        for player in players.values():
            player.reply = AnswerReplyModel(thinking="", action=action, defence=defence)

        state = await run_to_end(
            build_host(players, save_file, PretendChecker()), rounds=2
        )

        assert [claim["status"] for claim in state["claims"]] == [status] * 4
        assert [claim["turn"] for claim in state["claims"]] == [0, 1, 2, 3]
        assert players["PRO"].answered == ["c1", "c3"]
        assert players["CON"].answered == ["c2", "c4"]

    @pytest.mark.asyncio
    async def test_claims_that_are_not_refuted_need_no_answer(
        self, players: dict[Side, PretendPlayer], save_file: Path
    ) -> None:
        host = build_host(players, save_file, PretendChecker("Supported"))

        state = await run_to_end(host)

        assert [claim["status"] for claim in state["claims"]] == ["final"] * 2
        assert players["PRO"].answered == []

    @pytest.mark.asyncio
    async def test_claims_and_insults_lower_the_score(
        self, players: dict[Side, PretendPlayer], save_file: Path
    ) -> None:
        # Each side takes back one minor claim (-5), and PRO also insults (-10).
        host = build_host(
            players,
            save_file,
            PretendChecker(),
            PretendInsultChecker(),
            PretendJudge(),
        )

        state = await run_to_end(host)

        assert state["result"]["facts"] == {"PRO": 85, "CON": 95}
        assert state["result"]["final"] == {"PRO": 46, "CON": 50}
        assert state["result"]["winner"] == "CON"

import csv
from pathlib import Path
from uuid import uuid4

import pytest

from arena.debate.e7 import (
    HAND_CHECK_ANSWER,
    HAND_CHECK_FILE,
    MAX_FAILURES_IN_A_ROW,
    RESULTS_FILE,
    E7Runner,
    compute_results,
    load_finished_pairs,
    pick_motions,
    save_results,
)
from arena.debate.host import DebateHost
from arena.debate.models import (
    CheckedClaimModel,
    ClaimStatus,
    E7Condition,
    E7DebateModel,
    E7PairModel,
    E7SettingsModel,
    FoundClaimModel,
    Side,
    TurnModel,
    VerdictLabel,
)
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.models.motion import (
    DatasetMotionModel,
    MotionDataset,
    MotionModel,
    MotionSplit,
)
from tests.unit.debate.pretend import (
    PretendChecker,
    PretendJudge,
    PretendPlayer,
    build_host,
)

MOTIONS = [
    MotionModel.build_from_motion_text(text) for text in ("Ban cars.", "Ban cats.")
]


def build_settings(rounds: int = 1, judge_model: str = "judge") -> E7SettingsModel:
    return E7SettingsModel(
        rounds=rounds,
        is_fake=False,
        debater_model="debater",
        verifier_model="verifier",
        judge_model=judge_model,
        insult_checker="fake",
        verifier_think=False,
        verifier_tool_calls=8,
        verifier_samples=3,
        retrieval_method="r3",
    )


class CountingChecker(PretendChecker):
    """Counts the speeches it reads, and can crash on one."""

    def __init__(self) -> None:
        super().__init__()
        self.speeches: list[str] = []
        self.crash_at: int | None = None

    async def check(self, motion: str, turn: TurnModel) -> list[FoundClaimModel]:
        if len(self.speeches) == self.crash_at:
            raise ConnectionError("LM Studio stopped")
        self.speeches.append(turn.text)
        return await super().check(motion, turn)


class Lab:
    """An E7 run with pretend parts."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.players: dict[Side, PretendPlayer] = {
            "PRO": PretendPlayer("PRO"),
            "CON": PretendPlayer("CON"),
        }
        self.post_hoc_checker = CountingChecker()
        self.hosts: list[tuple[int, bool]] = []

    def build_host(self, seed: int, is_live: bool) -> DebateHost:
        self.hosts.append((seed, is_live))
        return build_host(
            self.players,
            self.folder / "debates.sqlite",
            fact_checker=PretendChecker() if is_live else None,
            judge=PretendJudge(),
            run_label=f"{is_live}{seed}",
        )

    def build_runner(self, settings: E7SettingsModel | None = None) -> E7Runner:
        return E7Runner(
            self.build_host,
            lambda run_label: self.post_hoc_checker,
            self.folder,
            settings or build_settings(),
        )


class TestPickMotions:
    def test_only_test_motions_and_more_keeps_the_first_ones(self) -> None:
        motions = [
            DatasetMotionModel(
                motion_id=uuid4(),
                motion_text=f"motion {number}",
                motion_dataset=MotionDataset.ARGKP,
                motion_split=MotionSplit.DEV if number < 3 else MotionSplit.TEST,
            )
            for number in range(12)
        ]

        few, many = pick_motions(motions, 4), pick_motions(motions[::-1], 100)

        assert len(few) == 4
        assert len(many) == 9
        assert many[:4] == few
        assert {motion.motion_split for motion in many} == {MotionSplit.TEST}


class TestE7Runner:
    @pytest.fixture
    def lab(self, tmp_path: Path) -> Lab:
        return Lab(tmp_path)

    @pytest.mark.asyncio
    async def test_a_pair_has_a_silent_debate_checked_later_and_a_live_one(
        self, lab: Lab
    ) -> None:
        pair = await lab.build_runner().run_pair(MOTIONS[0], seed=1)

        assert lab.hosts == [(1, False), (1, True)]
        assert pair.is_finished
        assert pair.silent is not None
        assert pair.live is not None
        # Nobody could answer in the silent debate; in the live one PRO took it back.
        assert [claim.status for claim in pair.silent.claims] == ["final"] * 2
        assert [claim.status for claim in pair.live.claims] == ["retracted"] * 2
        assert [(claim.id, claim.side) for claim in pair.silent.claims] == [
            ("c1", "PRO"),
            ("c2", "CON"),
        ]
        # Only the claims of the live debate were answered.
        assert lab.players["PRO"].answered == ["c1"]
        assert load_finished_pairs(lab.folder) == [pair]

    @pytest.mark.asyncio
    async def test_run_does_every_motion_with_the_first_seed_first(
        self, lab: Lab
    ) -> None:
        assert await lab.build_runner().run(MOTIONS, [1, 2]) == 0

        assert [seed for seed, is_live in lab.hosts if is_live] == [1, 1, 2, 2]
        assert len(load_finished_pairs(lab.folder)) == 4
        # Everything is done, so nothing runs again.
        lab.hosts.clear()
        assert await lab.build_runner().run(MOTIONS, [1, 2]) == 0
        assert lab.hosts == []

    @pytest.mark.asyncio
    async def test_a_stopped_run_continues_without_repeating_work(
        self, lab: Lab
    ) -> None:
        lab.post_hoc_checker.crash_at = 1
        assert await lab.build_runner().run(MOTIONS[:1], [1]) == 1
        assert load_finished_pairs(lab.folder) == []
        lab.post_hoc_checker.crash_at = None

        assert await lab.build_runner().run(MOTIONS[:1], [1]) == 0

        assert lab.post_hoc_checker.speeches == ["PRO speech 1", "CON speech 1"]
        assert lab.hosts == [(1, False), (1, True)]

    @pytest.mark.asyncio
    async def test_a_run_where_everything_fails_stops_early(self, lab: Lab) -> None:
        lab.players["PRO"].crash_at = 0

        unfinished = await lab.build_runner().run(MOTIONS, [1, 2, 3])

        assert unfinished == 6
        assert len(lab.hosts) == MAX_FAILURES_IN_A_ROW

    @pytest.mark.asyncio
    async def test_other_settings_in_the_same_folder_are_refused(
        self, lab: Lab
    ) -> None:
        await lab.build_runner().run(MOTIONS[:1], [1])

        with pytest.raises(AppException) as raised:
            await lab.build_runner(build_settings(judge_model="other")).run(
                MOTIONS, [1]
            )

        assert raised.value.error_code is AppErrorCode.EXPERIMENT_SETTINGS_CHANGED
        assert raised.value.details is not None
        assert raised.value.details[1:] == [
            {"setting": "judge_model", "saved": "judge", "now": "other"}
        ]


def build_claim(
    side: Side, label: VerdictLabel, status: ClaimStatus, gave_up: bool = False
) -> CheckedClaimModel:
    return CheckedClaimModel(
        text="a fact",
        label=label,
        id="c1",
        turn=0,
        side=side,
        status=status,
        gave_up=gave_up,
    )


def build_pair(
    judge: dict[Side, float],
    silent_claims: list[CheckedClaimModel],
    live_claims: list[CheckedClaimModel],
) -> E7PairModel:
    def build_debate(claims: list[CheckedClaimModel]) -> E7DebateModel:
        return E7DebateModel(
            turns=[],
            claims=claims,
            insults={"PRO": 0, "CON": 0},
            judge=judge,
            seconds=1,
        )

    return E7PairModel(
        motion_id="m",
        motion="Ban cars.",
        seed=1,
        silent=build_debate(silent_claims),
        live=build_debate(live_claims),
    )


class TestResults:
    @pytest.fixture
    def pairs(self) -> list[E7PairModel]:
        major, minor = "Refuted-major", "Refuted-minor"
        return [
            # PRO leads by 5 and loses 12 for a false fact, so CON wins; live, PRO
            # takes it back and loses 6, so CON still wins.
            build_pair(
                {"PRO": 75, "CON": 66},
                [build_claim("PRO", major, "final")],
                [
                    build_claim("PRO", major, "retracted"),
                    build_claim("CON", "Supported", "final"),
                ],
            ),
            # A tie that CON's false fact decides; live, its defence is accepted.
            build_pair(
                {"PRO": 50, "CON": 50},
                [
                    build_claim("CON", minor, "final"),
                    build_claim("CON", "Unverifiable", "final", gave_up=True),
                ],
                [build_claim("CON", minor, "overturned")],
            ),
        ]

    def test_compute_results_compares_the_three_conditions(
        self, pairs: list[E7PairModel]
    ) -> None:
        nobody, post_hoc, live = compute_results(pairs)

        assert (nobody.pro_wins, nobody.con_wins, nobody.ties) == (1, 0, 1)
        assert (post_hoc.pro_wins, post_hoc.con_wins, post_hoc.ties) == (1, 1, 0)
        assert (live.pro_wins, live.con_wins, live.ties) == (0, 1, 1)
        assert (nobody.winner_changed, nobody.winner_flipped) == (0, 0)
        assert (post_hoc.winner_changed, post_hoc.winner_flipped) == (2, 1)
        assert (live.winner_changed, live.winner_flipped) == (1, 1)
        # The same speeches, so the same claims.
        assert nobody.refuted_share == post_hoc.refuted_share == pytest.approx(2 / 3)
        assert (post_hoc.unverifiable, post_hoc.gave_up) == (1, 1)
        assert post_hoc.retraction_rate is None
        assert live.refuted_share == pytest.approx(2 / 3)
        assert live.retraction_rate == pytest.approx(1 / 2)
        assert live.overturned == 1

    def test_answers_filled_in_by_hand_are_never_overwritten(
        self, pairs: list[E7PairModel], tmp_path: Path
    ) -> None:
        path = tmp_path / HAND_CHECK_FILE

        def read_rows() -> list[dict[str, str]]:
            with path.open(encoding="utf-8-sig", newline="") as file:
                return list(csv.DictReader(file))

        save_results(tmp_path, compute_results(pairs[:1]), pairs[:1])
        assert len(read_rows()) == 2
        # Still empty, so it is written again with the new debates.
        save_results(tmp_path, compute_results(pairs), pairs)
        rows = read_rows()
        assert len(rows) == 4
        assert {row["condition"] for row in rows} == {
            E7Condition.POST_HOC.value,
            E7Condition.LIVE.value,
        }

        rows[0][HAND_CHECK_ANSWER] = "yes"
        with path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        save_results(tmp_path, compute_results(pairs[:1]), pairs[:1])

        assert read_rows() == rows
        assert (tmp_path / RESULTS_FILE).exists()

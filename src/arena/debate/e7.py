"""
E7, our main experiment: do the debaters make up fewer facts when a fact-checker
corrects them during the debate?

For every motion and seed there are two debates. In the silent one nobody checks
anything, and its speeches are checked after it ended. In the live one the fact-checker
takes part. That gives the three conditions: "no verifier" and "post-hoc" are the same
speeches, without and with the penalties, and "live" is the second debate.
"""

import asyncio
import csv
from collections.abc import Callable, Sequence
from pathlib import Path
from random import Random

from arena.config.logging import get_logger
from arena.debate.checkers import FactChecker
from arena.debate.host import DebateHost, DebateState
from arena.debate.models import (
    CheckedClaimModel,
    E7Condition,
    E7DebateModel,
    E7PairModel,
    E7ResultModel,
    E7SettingsModel,
    TurnModel,
)
from arena.debate.scoring import score_debate
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.models.motion import DatasetMotionModel, MotionModel, MotionSplit

logger = get_logger(__name__)

# Fixed, so every computer picks the same motions, and more motions keep the first ones.
MOTION_ORDER_SEED = 7
# When everything fails, something is broken, for example the model server stopped.
MAX_FAILURES_IN_A_ROW = 3
HAND_CHECK_CLAIMS = 30

SETTINGS_FILE = "settings.json"
PAIRS_FOLDER = "pairs"
RESULTS_FILE = "results.json"
HAND_CHECK_FILE = "check-by-hand.csv"
HAND_CHECK_ANSWER = "is the label right? (yes/no)"
HAND_CHECK_COLUMNS = [
    "condition",
    "motion",
    "seed",
    "side",
    "claim",
    "label",
    "reason",
    HAND_CHECK_ANSWER,
]


def pick_motions(
    motions: Sequence[DatasetMotionModel], count: int
) -> list[DatasetMotionModel]:
    """
    Pick test motions in a random order that is always the same.

    :param motions: Every motion of data/motions.jsonl
    :param count: How many to pick
    :return: The motions; fewer when there aren't enough
    """
    test_motions = sorted(
        (motion for motion in motions if motion.motion_split is MotionSplit.TEST),
        key=lambda motion: str(motion.motion_id),
    )
    Random(MOTION_ORDER_SEED).shuffle(test_motions)
    return test_motions[:count]


class E7Runner:
    """
    Runs the debates of E7 one after another and saves after every part, so it can be
    stopped at any time: the same command continues where it was.
    """

    def __init__(
        self,
        build_host: Callable[[int, bool], DebateHost],
        build_fact_checker: Callable[[str], FactChecker],
        folder: Path,
        settings: E7SettingsModel,
    ) -> None:
        """
        :param build_host: Builds the host for a seed, with the live fact-checker or
            without one
        :param build_fact_checker: Builds the fact-checker that reads the silent debate
            afterwards, for a run label
        :param folder: Where everything is saved
        :param settings: What must stay the same during the whole run
        """
        self._build_host = build_host
        self._build_fact_checker = build_fact_checker
        self._folder = folder
        self._settings = settings

    async def run(self, motions: Sequence[MotionModel], seeds: Sequence[int]) -> int:
        """
        Run every debate that isn't finished yet. One that fails is skipped; the next
        run continues it.

        :param motions: The motions debated
        :param seeds: The seeds; each motion is debated once with each
        :return: How many pairs of debates are still unfinished
        :raises AppException: EXPERIMENT_SETTINGS_CHANGED when the folder holds debates
            made with other settings
        """
        await asyncio.to_thread(self._check_settings)
        # Every motion with the first seed first, so a run cut short is still useful.
        jobs = [(motion, seed) for seed in seeds for motion in motions]
        finished = failures_in_a_row = 0
        for number, (motion, seed) in enumerate(jobs, start=1):
            logger.info(
                "Pair {} of {}: seed {}, {}",
                number,
                len(jobs),
                seed,
                motion.motion_text,
            )
            try:
                await self.run_pair(motion, seed)
            except Exception:
                logger.exception("This pair failed; the next run continues it")
                failures_in_a_row += 1
                if failures_in_a_row == MAX_FAILURES_IN_A_ROW:
                    logger.error(
                        "{} pairs failed in a row, stopping", failures_in_a_row
                    )
                    break
                continue
            finished += 1
            failures_in_a_row = 0
        return len(jobs) - finished

    async def run_pair(self, motion: MotionModel, seed: int) -> E7PairModel:
        """
        Run the silent debate, check its speeches, then run the live debate.

        :param motion: The motion debated
        :param seed: Seed of the players
        :return: The finished pair; at once when it was finished before
        :raises AppException: when a step fails; the parts before it stay saved
        """
        path = self._folder / PAIRS_FOLDER / f"{motion.motion_id}-seed{seed}.json"
        pair = await asyncio.to_thread(self._load_pair, path) or E7PairModel(
            motion_id=str(motion.motion_id), motion=motion.motion_text, seed=seed
        )
        if pair.silent is None:
            pair.silent = await self._run_debate(motion.motion_text, seed, False)
            await asyncio.to_thread(self._save_pair, path, pair)
        fact_checker = self._build_fact_checker(f"e7-post-hoc-seed{seed} ")
        while pair.checked_speeches < len(pair.silent.turns):
            await self._check_next_speech(pair, pair.silent, fact_checker)
            await asyncio.to_thread(self._save_pair, path, pair)
        if pair.live is None:
            pair.live = await self._run_debate(motion.motion_text, seed, True)
            await asyncio.to_thread(self._save_pair, path, pair)
            claims = [*pair.silent.claims, *pair.live.claims]
            logger.info(
                "Pair done: {} claims checked, {} refuted, {} without a real verdict",
                len(claims),
                sum(claim.is_refuted for claim in claims),
                sum(claim.gave_up for claim in claims),
            )
        return pair

    async def _run_debate(
        self, motion_text: str, seed: int, is_live: bool
    ) -> E7DebateModel:
        """Run one debate to its end, or continue it."""
        host = self._build_host(seed, is_live)
        last_state: DebateState | None = None
        async for state in host.run(motion_text, self._settings.rounds):
            last_state = state
            if state["steps"]:
                step = state["steps"][-1]
                logger.info(
                    "  {} debate, step {}: {} took {} s",
                    "live" if is_live else "silent",
                    len(state["steps"]),
                    step["step"],
                    step["seconds"],
                )
        if last_state is None or not last_state["result"]:
            raise RuntimeError("The debate ended without a result")
        return E7DebateModel(
            turns=[TurnModel(**turn) for turn in last_state["turns"]],
            claims=[CheckedClaimModel(**claim) for claim in last_state["claims"]],
            insults=last_state["insults"],
            judge=last_state["result"]["judge"],
            seconds=sum(step["seconds"] for step in last_state["steps"]),
        )

    @staticmethod
    async def _check_next_speech(
        pair: E7PairModel, silent: E7DebateModel, fact_checker: FactChecker
    ) -> None:
        """Check one more speech of the silent debate; its player can't answer."""
        number = pair.checked_speeches
        turn = silent.turns[number]
        for found in await fact_checker.check(pair.motion, turn):
            silent.claims.append(
                CheckedClaimModel(
                    **found.model_dump(),
                    id=f"c{len(silent.claims) + 1}",
                    turn=number,
                    side=turn.side,
                    status="final",
                )
            )
        pair.checked_speeches += 1
        logger.info("  Checked speech {} of {}", number + 1, len(silent.turns))

    def _check_settings(self) -> None:
        """Save the settings the first time; later they must be the same."""
        path = self._folder / SETTINGS_FILE
        if not path.exists():
            _write_text(path, self._settings.model_dump_json(indent=2))
            return
        saved = E7SettingsModel.model_validate_json(path.read_text(encoding="utf-8"))
        changes = [
            {"setting": name, "saved": value, "now": getattr(self._settings, name)}
            for name, value in saved
            if value != getattr(self._settings, name)
        ]
        if changes:
            raise AppException(
                AppErrorCode.EXPERIMENT_SETTINGS_CHANGED,
                details=[{"folder": str(self._folder)}, *changes],
            )

    @staticmethod
    def _load_pair(path: Path) -> E7PairModel | None:
        """Read a saved pair; None when it wasn't started."""
        if not path.exists():
            return None
        return E7PairModel.model_validate_json(path.read_text(encoding="utf-8"))

    @staticmethod
    def _save_pair(path: Path, pair: E7PairModel) -> None:
        """Save a pair."""
        _write_text(path, pair.model_dump_json(indent=1))


def load_finished_pairs(folder: Path) -> list[E7PairModel]:
    """
    Load the finished pairs of a run.

    :param folder: Folder of the run
    :return: The pairs, in the same order every time
    """
    pairs = [
        E7PairModel.model_validate_json(path.read_text(encoding="utf-8"))
        for path in sorted((folder / PAIRS_FOLDER).glob("*.json"))
    ]
    return [pair for pair in pairs if pair.is_finished]


def compute_results(pairs: Sequence[E7PairModel]) -> list[E7ResultModel]:
    """
    Compute the numbers of the three conditions.

    "No verifier" shows the refuted claims too: they are the ones found afterwards, but
    they cost nothing, because in that condition only the judge decides.

    :param pairs: The finished pairs
    :return: One result for each condition
    """
    winners = {
        condition: [_find_winner(pair, condition) for pair in pairs]
        for condition in E7Condition
    }
    results = []
    for condition in E7Condition:
        claims = [
            claim
            for pair in pairs
            for claim in _get_debate(pair, is_live=condition is E7Condition.LIVE).claims
        ]
        both = list(
            zip(winners[E7Condition.NO_VERIFIER], winners[condition], strict=True)
        )
        results.append(
            E7ResultModel(
                condition=condition,
                debates=len(pairs),
                claims=len(claims),
                refuted=sum(claim.is_refuted for claim in claims),
                unverifiable=sum(claim.label == "Unverifiable" for claim in claims),
                gave_up=sum(claim.gave_up for claim in claims),
                retracted=sum(claim.status == "retracted" for claim in claims),
                overturned=sum(claim.status == "overturned" for claim in claims),
                pro_wins=winners[condition].count("PRO"),
                con_wins=winners[condition].count("CON"),
                ties=winners[condition].count("tie"),
                winner_changed=sum(before != after for before, after in both),
                winner_flipped=sum(
                    before != after and "tie" not in (before, after)
                    for before, after in both
                ),
            )
        )
    return results


def save_results(
    folder: Path, results: Sequence[E7ResultModel], pairs: Sequence[E7PairModel]
) -> None:
    """
    Save the numbers, and a random sample of refuted claims for us to check by hand.

    :param folder: Folder of the run
    :param results: The numbers of each condition
    :param pairs: The finished pairs
    """
    rows = ",\n".join(result.model_dump_json(indent=2) for result in results)
    _write_text(folder / RESULTS_FILE, f"[\n{rows}\n]\n")
    refuted = [
        (condition, pair, claim)
        for pair in pairs
        for condition in (E7Condition.POST_HOC, E7Condition.LIVE)
        for claim in _get_debate(pair, is_live=condition is E7Condition.LIVE).claims
        if claim.is_refuted
    ]
    sample = Random(MOTION_ORDER_SEED).sample(
        refuted, min(HAND_CHECK_CLAIMS, len(refuted))
    )
    path = folder / HAND_CHECK_FILE
    if _is_filled_in(path):
        logger.info("Kept {}, because somebody filled in answers", path)
        return
    # With this encoding Excel shows every letter correctly.
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, HAND_CHECK_COLUMNS)
        writer.writeheader()
        for condition, pair, claim in sample:
            writer.writerow(
                {
                    "condition": condition.value,
                    "motion": pair.motion,
                    "seed": pair.seed,
                    "side": claim.side,
                    "claim": claim.text,
                    "label": claim.label,
                    "reason": claim.reason,
                    HAND_CHECK_ANSWER: "",
                }
            )


def _is_filled_in(path: Path) -> bool:
    """Whether somebody already wrote an answer in the hand-check file."""
    if not path.exists():
        return False
    with path.open(encoding="utf-8-sig", newline="") as file:
        return any(
            (row.get(HAND_CHECK_ANSWER) or "").strip() for row in csv.DictReader(file)
        )


def _get_debate(pair: E7PairModel, is_live: bool) -> E7DebateModel:
    """Get one debate of a finished pair."""
    debate = pair.live if is_live else pair.silent
    if debate is None:
        raise ValueError("The pair isn't finished")
    return debate


def _find_winner(pair: E7PairModel, condition: E7Condition) -> str:
    """Compute who wins a pair's debate under one condition."""
    debate = _get_debate(pair, is_live=condition is E7Condition.LIVE)
    claims = [] if condition is E7Condition.NO_VERIFIER else debate.claims
    return score_debate(debate.judge, claims, debate.insults).winner


def _write_text(path: Path, text: str) -> None:
    """Write a whole file or nothing, so a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(text, encoding="utf-8")
    temporary_path.replace(path)

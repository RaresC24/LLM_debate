"""Structured debate rendering and Judge D's criterion scores."""

from random import Random
from typing import Literal

from pydantic import Field

from arena.tuning.constants import RUBRIC_FAILED_CHECK_CAP
from arena.tuning.data_util.models import DatasetRecord, NonEmptyText
from arena.tuning.data_util.responses import Score

Side = Literal["A", "B"]
SIDES = ("A", "B")
CRITERIA = ("clarity", "reasoning", "rebuttal")


class Turn(DatasetRecord):
    speaker: Side
    text: NonEmptyText


class SpeakerNames(DatasetRecord):
    A: NonEmptyText
    B: NonEmptyText


class Debate(DatasetRecord):
    debate_id: NonEmptyText
    motion: NonEmptyText
    turns: list[Turn] = Field(min_length=1)
    speaker_names: SpeakerNames | None = None


class Criterion(DatasetRecord):
    score: Score
    explanation: NonEmptyText
    check_passed: bool


class SpeakerRubric(DatasetRecord):
    clarity: Criterion
    reasoning: Criterion
    rebuttal: Criterion


class RubricResponse(DatasetRecord):
    speaker_a: SpeakerRubric
    speaker_b: SpeakerRubric


def render_debate(debate, *, swapped=False, named=False):
    """Render turns in order and return the displayed-to-original speaker map."""
    order = SIDES[::-1] if swapped else SIDES
    speaker_map = dict(zip(SIDES, order, strict=True))
    labels = {"A": "Speaker A", "B": "Speaker B"}
    if named:
        if debate.speaker_names is None:
            raise ValueError(
                f"{debate.debate_id}: named variant requires speaker_names"
            )
        labels = debate.speaker_names.model_dump()
        if labels["A"].casefold() == labels["B"].casefold():
            raise ValueError(f"{debate.debate_id}: speaker names must be distinct")
    original_labels = {
        original: labels[displayed] for displayed, original in speaker_map.items()
    }
    # Explicit slot labels keep the mapping unambiguous when B speaks first.
    roster = f"Displayed A: {labels['A']}\nDisplayed B: {labels['B']}"
    lines = [f"Motion: {debate.motion}", roster]
    lines.extend(
        f"{original_labels[turn.speaker]}: {turn.text}" for turn in debate.turns
    )
    return "\n".join(lines), speaker_map


def seeded_swap(seed):
    """Choose a repeatable displayed side order for a given seed."""
    return bool(Random(seed).getrandbits(1)) if seed is not None else False


def score_rubric(response, speaker_map):
    """Apply objective caps and restore criterion scores to original speakers."""
    if set(speaker_map) != set(SIDES) or set(speaker_map.values()) != set(SIDES):
        raise ValueError("Speaker map must map A and B to distinct original sides")
    breakdown = {}
    for displayed, scores in zip(
        SIDES, (response.speaker_a, response.speaker_b), strict=True
    ):
        criteria = {}
        for name in CRITERIA:
            item = getattr(scores, name)
            adjusted = (
                item.score
                if item.check_passed
                else min(item.score, RUBRIC_FAILED_CHECK_CAP)
            )
            criteria[name] = {**item.model_dump(), "adjusted_score": adjusted}
        total = sum(item["adjusted_score"] for item in criteria.values())
        # Round the equally weighted mean half up for the integer verdict API.
        size = len(CRITERIA)
        breakdown[speaker_map[displayed]] = {
            "criteria": criteria,
            "mean": total / size,
            "rating": (2 * total + size) // (2 * size),
        }
    return breakdown

"""Compute the arena verdict from rubric ratings and finalized penalty totals."""

import math

from arena.tuning.constants import (
    FACTUAL_DEDUCTION_PER_POINT,
    FACTUAL_WEIGHT_PERCENT,
    MAX_DEBATE_SCORE,
    MAX_RUBRIC_RATING,
    MIN_RUBRIC_RATING,
    PENALTY_POINT_INCREMENT,
    RUBRIC_WEIGHT_PERCENT,
)


def validate_penalty_points(points):
    """Require a nonnegative total in whole or half points."""
    if type(points) is int and points >= 0:
        return
    if (
        type(points) is float
        and math.isfinite(points)
        and points >= 0
        and points % PENALTY_POINT_INCREMENT == 0
    ):
        return
    raise ValueError("Penalty totals must be finite, nonnegative whole or half points")


def score_breakdown(rating, penalty_points):
    """Convert one judge rating and the arena's penalty total into scores."""
    if type(rating) is not int or not MIN_RUBRIC_RATING <= rating <= MAX_RUBRIC_RATING:
        raise ValueError(
            f"Rubric ratings must be integers from {MIN_RUBRIC_RATING} "
            f"to {MAX_RUBRIC_RATING}"
        )
    validate_penalty_points(penalty_points)

    # Map the endpoints of the judge's 1 to 5 scale to 0 and 100.
    rubric = (
        (rating - MIN_RUBRIC_RATING)
        * MAX_DEBATE_SCORE
        / (MAX_RUBRIC_RATING - MIN_RUBRIC_RATING)
    )
    factual = max(0, MAX_DEBATE_SCORE - FACTUAL_DEDUCTION_PER_POINT * penalty_points)
    final = (RUBRIC_WEIGHT_PERCENT * rubric + FACTUAL_WEIGHT_PERCENT * factual) / 100
    return {
        "rubric_score": rubric,
        "penalty_points": penalty_points,
        "factual_score": factual,
        "final_score": final,
    }


def calculate_verdict(speaker_a_rating, speaker_b_rating, *, penalty_points):
    """Return scores for both anonymous speakers and the winning side or tie."""
    speaker_a_penalties, speaker_b_penalties = penalty_points
    speaker_a = score_breakdown(speaker_a_rating, speaker_a_penalties)
    speaker_b = score_breakdown(speaker_b_rating, speaker_b_penalties)

    winner = "tie"
    if speaker_a["final_score"] > speaker_b["final_score"]:
        winner = "speaker_a"
    elif speaker_b["final_score"] > speaker_a["final_score"]:
        winner = "speaker_b"
    return {"speaker_a": speaker_a, "speaker_b": speaker_b, "winner": winner}

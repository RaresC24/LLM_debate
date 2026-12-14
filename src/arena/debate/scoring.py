from collections.abc import Mapping, Sequence

from arena.debate.models import (
    CheckedClaimModel,
    DebateScoreModel,
    Side,
    VerdictLabel,
)

JUDGE_WEIGHT = 0.6
FACTS_WEIGHT = 0.4
MAX_SCORE = 100
COST_PER_PENALTY_POINT = 10
# Our own choice: the plan asks for an insult penalty but gives no number.
COST_PER_INSULT = 10
# The labels that aren't listed cost nothing.
PENALTY_POINTS: dict[VerdictLabel, int] = {"Refuted-minor": 1, "Refuted-major": 3}


def compute_penalty(claim: CheckedClaimModel) -> float:
    """
    Count the penalty points of one claim: half when it was taken back, none when its
    defence was accepted.

    :param claim: The checked claim
    :return: Its penalty points
    """
    if claim.status == "overturned":
        return 0
    penalty_points = PENALTY_POINTS.get(claim.label, 0)
    return penalty_points / 2 if claim.status == "retracted" else penalty_points


def compute_fact_score(
    side: Side, claims: Sequence[CheckedClaimModel], insult_count: int
) -> float:
    """
    Compute the fact score of one side: 100 minus its penalties, never below 0.

    :param side: The side to score
    :param claims: The checked claims of both sides
    :param insult_count: How many speeches of this side had insults
    :return: The fact score
    """
    penalty_points = sum(
        compute_penalty(claim) for claim in claims if claim.side == side
    )
    return max(
        0,
        MAX_SCORE
        - COST_PER_PENALTY_POINT * penalty_points
        - COST_PER_INSULT * insult_count,
    )


def score_debate(
    judge_scores: Mapping[Side, float] | None,
    claims: Sequence[CheckedClaimModel],
    insults: Mapping[Side, int],
) -> DebateScoreModel:
    """
    Compute the result: 60% the judge's score and 40% the fact score.

    :param judge_scores: The judge's score of each side; None without a judge
    :param claims: The checked claims of both sides
    :param insults: How many speeches of each side had insults
    :return: The scores and the winner; without a judge nobody wins
    """
    facts: dict[Side, float] = {
        "PRO": compute_fact_score("PRO", claims, insults["PRO"]),
        "CON": compute_fact_score("CON", claims, insults["CON"]),
    }
    if judge_scores is None:
        return DebateScoreModel(
            judge=None, facts=facts, final=None, winner="not judged yet"
        )
    final: dict[Side, float] = {
        side: round(JUDGE_WEIGHT * judge_scores[side] + FACTS_WEIGHT * facts[side], 2)
        for side in facts
    }
    if final["PRO"] == final["CON"]:
        winner = "tie"
    else:
        winner = "PRO" if final["PRO"] > final["CON"] else "CON"
    return DebateScoreModel(
        judge=dict(judge_scores), facts=facts, final=final, winner=winner
    )

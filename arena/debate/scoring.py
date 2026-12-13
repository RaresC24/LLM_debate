"""The score. Simple maths, no AI.

    final score = 60% judge score + 40% fact score        (all from 0 to 100)
    fact score  = 100 - 10 for every penalty point - 10 for every speech with insults, never below 0
"""

from players import Claim, Side

JUDGE_SHARE = 0.6
FACT_SHARE = 0.4
COST_PER_POINT = 10
COST_PER_INSULT = 10  # our own choice: the plan asks for an insult penalty but gives no number
POINTS = {"Refuted-minor": 1, "Refuted-major": 3}  # all other labels cost nothing


def penalty(claim: Claim) -> float:
    """The penalty points for one claim."""
    if claim.status == "overturned":  # the player was right after all
        return 0
    points = POINTS.get(claim.label, 0)
    return points / 2 if claim.status == "retracted" else points


def fact_score(side: Side, claims: list[Claim], insults: int) -> float:
    points = sum(penalty(claim) for claim in claims if claim.side == side)
    return max(0, 100 - COST_PER_POINT * points - COST_PER_INSULT * insults)


def result(judge_scores: dict[Side, float] | None, claims: list[Claim], insults: dict[Side, int]) -> dict:
    """The scores of both sides and the winner. Without a judge there is no final score and no winner."""
    facts = {side: fact_score(side, claims, insults[side]) for side in ("PRO", "CON")}
    if judge_scores is None:
        return {"judge": None, "facts": facts, "final": None, "winner": "not judged yet"}
    final = {side: round(JUDGE_SHARE * judge_scores[side] + FACT_SHARE * facts[side], 2) for side in ("PRO", "CON")}
    winner = "tie" if final["PRO"] == final["CON"] else max(final, key=final.get)
    return {"judge": judge_scores, "facts": facts, "final": final, "winner": winner}

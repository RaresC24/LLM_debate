import pytest

from arena.debate.models import CheckedClaimModel, ClaimStatus, Side, VerdictLabel
from arena.debate.scoring import compute_penalty, score_debate

NO_INSULTS: dict[Side, int] = {"PRO": 0, "CON": 0}


def build_claim(label: VerdictLabel, status: ClaimStatus) -> CheckedClaimModel:
    return CheckedClaimModel(
        id="c1", turn=0, side="PRO", text="x", label=label, status=status
    )


class TestScoring:
    @pytest.mark.parametrize(
        ("label", "status", "penalty_points"),
        [
            ("Refuted-minor", "upheld", 1),
            ("Refuted-major", "upheld", 3),
            ("Refuted-minor", "retracted", 0.5),
            ("Refuted-major", "retracted", 1.5),
            ("Refuted-minor", "overturned", 0),
            ("Refuted-major", "overturned", 0),
            ("Supported", "final", 0),
            ("Unverifiable", "final", 0),
        ],
    )
    def test_compute_penalty(
        self, label: VerdictLabel, status: ClaimStatus, penalty_points: float
    ) -> None:
        assert compute_penalty(build_claim(label, status)) == penalty_points

    def test_final_score_is_60_percent_judge_and_40_percent_facts(self) -> None:
        score = score_debate(
            {"PRO": 80, "CON": 70}, [build_claim("Refuted-major", "upheld")], NO_INSULTS
        )

        assert score.facts == {"PRO": 70, "CON": 100}
        assert score.final == {"PRO": 76, "CON": 82}  # 48 + 28 and 42 + 40
        # PRO argued better, but the facts changed the winner.
        assert score.winner == "CON"

    def test_insults_cost_points(self) -> None:
        score = score_debate(None, [], {"PRO": 2, "CON": 0})

        assert score.facts == {"PRO": 80, "CON": 100}

    def test_fact_score_is_never_below_zero(self) -> None:
        claims = [build_claim("Refuted-major", "upheld")] * 5

        assert score_debate(None, claims, {"PRO": 1, "CON": 0}).facts["PRO"] == 0

    def test_equal_scores_are_a_tie(self) -> None:
        assert score_debate({"PRO": 50, "CON": 50}, [], NO_INSULTS).winner == "tie"

    def test_without_a_judge_nobody_wins(self) -> None:
        score = score_debate(None, [], NO_INSULTS)

        assert score.final is None
        assert score.winner == "not judged yet"

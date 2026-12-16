from pathlib import Path

import pytest

from arena.web.models.research_coverage import ResearchCoverageSummaryModel


def build_summary(
    pro_key_point_count: int,
    pro_covered_count: int,
    con_key_point_count: int,
    con_covered_count: int,
) -> ResearchCoverageSummaryModel:
    return ResearchCoverageSummaryModel(
        coverage_file=Path("coverage.jsonl"),
        motion_count=1,
        skipped_motion_count=0,
        pro_key_point_count=pro_key_point_count,
        pro_covered_count=pro_covered_count,
        con_key_point_count=con_key_point_count,
        con_covered_count=con_covered_count,
    )


class TestResearchCoverageSummaryModel:
    @pytest.mark.parametrize(
        ("counts", "expected_share"),
        [((4, 3, 4, 1), 0.5), ((2, 2, 3, 0), 0.4), ((3, 3, 0, 0), 1.0)],
    )
    def test_covered_share_is_covered_over_measured_key_points(
        self, counts: tuple[int, int, int, int], expected_share: float
    ) -> None:
        assert build_summary(*counts).covered_share == pytest.approx(expected_share)

    def test_covered_share_is_zero_when_no_key_point_was_measured(self) -> None:
        assert build_summary(0, 0, 0, 0).covered_share == 0.0

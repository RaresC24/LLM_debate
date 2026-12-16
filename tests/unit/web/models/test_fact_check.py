from datetime import date

import pytest

from arena.web.models.fact_check import FactCheckModel
from tests.unit.web.web_builders import build_fact_check


class TestFactCheckModel:
    @pytest.mark.parametrize(
        ("date_value", "expected_date"),
        [
            ("2014-10-02T15:01:23Z", date(2014, 10, 2)),
            (" 2020-06-01 ", date(2020, 6, 1)),
            ("June 1, 2020", None),
            ("", None),
            (date(2021, 3, 4), date(2021, 3, 4)),
            (None, None),
        ],
    )
    def test_validate_dates_reads_a_date_or_a_timestamp(
        self, date_value: object, expected_date: date | None
    ) -> None:
        fact_check_data = build_fact_check().model_dump()
        fact_check_data["claim_date"] = date_value
        fact_check_data["review_date"] = date_value

        fact_check = FactCheckModel.model_validate(fact_check_data)

        assert fact_check.claim_date == expected_date
        assert fact_check.review_date == expected_date

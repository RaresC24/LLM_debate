from datetime import date
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FactCheckModel(BaseModel):
    """
    A fact check: a verdict a fact-checking organisation published on one claim,
    a line of `data/factchecks.jsonl`.
    """

    model_config = ConfigDict(frozen=True)

    review_url: str = Field(description="URL of the published fact check")
    claim_text: str = Field(
        min_length=1,
        description="The claim that was checked, as the publisher states it",
    )
    claimant: str | None = Field(description="Who made the claim; None when unknown")
    claim_date: date | None = Field(
        description="When the claim was made; None when unknown"
    )
    textual_rating: str = Field(
        min_length=1,
        description="The publisher's own verdict, e.g. 'False' or 'Mostly true'",
    )
    publisher_name: str | None = Field(
        description="Organisation that published the fact check; None when unknown"
    )
    review_date: date | None = Field(
        description="When the fact check was published; None when unknown"
    )
    language_code: str | None = Field(
        description="Language of the fact check, e.g. 'en'; None when unknown"
    )

    @field_validator("claim_date", "review_date", mode="before")
    @classmethod
    def validate_dates(cls, date_value: Any) -> Any:
        """
        Read a date or a timestamp ("2014-10-02T15:01:23Z") as its date; a text
        that isn't one becomes None, since publishers write dates loosely.

        :param date_value: The value given for the field
        :return: The date, None, or the value unchanged when it isn't a text
        """
        if not isinstance(date_value, str):
            return date_value
        try:
            return date.fromisoformat(date_value.strip()[:10])
        except ValueError:
            return None


class FactCheckHarvestSummaryModel(BaseModel):
    """What one harvest found and where it was merged."""

    model_config = ConfigDict(frozen=True)

    fact_check_file: Path = Field(description="JSON-lines file the fact checks went to")
    query_count: int = Field(ge=0, description="Queries sent to the Fact Check API")
    source_url_count: int = Field(ge=0, description="Pages read for ClaimReview markup")
    failed_page_count: int = Field(ge=0, description="Pages that couldn't be read")
    found_count: int = Field(
        ge=0, description="Fact checks found, before merging by review URL"
    )
    fact_check_count: int = Field(ge=0, description="Fact checks in the file now")

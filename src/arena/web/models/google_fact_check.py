from pydantic import BaseModel, Field


class GooglePublisherModel(BaseModel):
    """The organisation behind a fact check, as the Fact Check API names it."""

    name: str | None = Field(default=None, description="Name of the organisation")


class GoogleClaimReviewModel(BaseModel):
    """One publisher's fact check of a claim, as the Fact Check API returns it."""

    publisher: GooglePublisherModel | None = Field(
        default=None, description="Who published the fact check"
    )
    url: str = Field(description="URL of the fact check")
    review_date: str | None = Field(
        default=None, alias="reviewDate", description="When it was published"
    )
    textual_rating: str | None = Field(
        default=None, alias="textualRating", description="The publisher's verdict"
    )
    language_code: str | None = Field(
        default=None, alias="languageCode", description="Language of the fact check"
    )


class GoogleClaimModel(BaseModel):
    """A claim and its fact checks, as the Fact Check API returns it."""

    text: str | None = Field(default=None, description="The claim")
    claimant: str | None = Field(default=None, description="Who made the claim")
    claim_date: str | None = Field(
        default=None, alias="claimDate", description="When the claim was made"
    )
    claim_reviews: list[GoogleClaimReviewModel] = Field(
        default_factory=list, alias="claimReview", description="Its fact checks"
    )


class GoogleClaimSearchResponseModel(BaseModel):
    """One page of a `claims:search` answer of the Fact Check API."""

    claims: list[GoogleClaimModel] = Field(
        default_factory=list, description="Claims that match the query"
    )
    next_page_token: str | None = Field(
        default=None,
        alias="nextPageToken",
        description="Token of the next page; None or empty on the last page",
    )

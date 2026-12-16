from pydantic import SecretStr, ValidationError

from arena.config.logging import get_logger
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.http_client import HttpClient
from arena.models.http import HttpMethod
from arena.web.helper.source_url_helper import SourceUrlHelper
from arena.web.models.fact_check import FactCheckModel
from arena.web.models.google_fact_check import (
    GoogleClaimModel,
    GoogleClaimReviewModel,
    GoogleClaimSearchResponseModel,
)

logger = get_logger(__name__)

GOOGLE_FACT_CHECK_SEARCH_URL = (
    "https://factchecktools.googleapis.com/v1alpha1/claims:search"
)
GOOGLE_API_KEY_HEADER = "X-Goog-Api-Key"
GOOGLE_FACT_CHECK_LANGUAGE_CODE = "en"
GOOGLE_FACT_CHECK_PAGE_SIZE = 50
GOOGLE_FACT_CHECK_MAX_PAGES = 4


class GoogleFactCheckClient:
    """
    Searches the fact checks Google's Fact Check Tools API collects from
    fact-checking organisations, through the shared HTTP client.

    The key goes in a header, never in the URL, so it can't reach a log line.
    Searches are in English, the language of the debates. Stateless; built with
    the fact-check service when the key is set.
    """

    def __init__(self, http_client: HttpClient, api_key: SecretStr) -> None:
        """
        :param http_client: Client that sends the search requests
        :param api_key: Key of the Fact Check Tools API
        """
        self._http_client = http_client
        self._api_key = api_key

    async def find_fact_checks(self, query: str) -> list[FactCheckModel]:
        """
        Find the published fact checks of claims that match a query.

        Reads at most GOOGLE_FACT_CHECK_MAX_PAGES pages of
        GOOGLE_FACT_CHECK_PAGE_SIZE claims. A claim with several reviews gives one
        fact check per review; a claim without text, or a review without a rating
        or an http(s) URL, is left out.

        :param query: What the claims should be about
        :return: The fact checks, in the API's order; empty when nothing matches
        :raises AppException: FACT_CHECK_API_REQUEST_FAILED when the API can't
            answer or answers in an unexpected shape; an error answer's details
            (method, URL, status) are kept
        """
        fact_checks: list[FactCheckModel] = []
        page_token: str | None = None
        for _ in range(GOOGLE_FACT_CHECK_MAX_PAGES):
            search_response = await self._find_claim_page(query, page_token)
            for google_claim in search_response.claims:
                fact_checks.extend(self._build_fact_checks(google_claim))
            page_token = search_response.next_page_token
            if not page_token:
                break
        logger.debug("The Fact Check API found {} fact checks", len(fact_checks))
        return fact_checks

    async def _find_claim_page(
        self, query: str, page_token: str | None
    ) -> GoogleClaimSearchResponseModel:
        """
        Ask for one page of claims, the first when there is no page token.

        :raises AppException: FACT_CHECK_API_REQUEST_FAILED when the request fails
            or the answer has an unexpected shape
        """
        query_params: dict[str, str | int] = {
            "query": query,
            "languageCode": GOOGLE_FACT_CHECK_LANGUAGE_CODE,
            "pageSize": GOOGLE_FACT_CHECK_PAGE_SIZE,
        }
        if page_token:
            query_params["pageToken"] = page_token
        try:
            http_response = await self._http_client.send_request(
                HttpMethod.GET,
                GOOGLE_FACT_CHECK_SEARCH_URL,
                headers={GOOGLE_API_KEY_HEADER: self._api_key.get_secret_value()},
                query_params=query_params,
            )
            return GoogleClaimSearchResponseModel.model_validate(
                http_response.json_body
            )
        except AppException as error:
            # The cause was logged where it was raised.
            logger.error(
                "Searching the Fact Check API failed with {}", error.error_code.name
            )
            raise AppException(
                AppErrorCode.FACT_CHECK_API_REQUEST_FAILED, details=error.details
            ) from error
        except ValidationError as error:
            logger.exception("Reading the Fact Check API answer failed")
            raise AppException(AppErrorCode.FACT_CHECK_API_REQUEST_FAILED) from error

    @classmethod
    def _build_fact_checks(cls, google_claim: GoogleClaimModel) -> list[FactCheckModel]:
        """Turn each rated review with an http(s) URL into a fact check."""
        claim_text = cls._build_text(google_claim.text)
        if claim_text is None:
            return []
        return [
            cls._build_fact_check(google_claim, claim_text, claim_review)
            for claim_review in google_claim.claim_reviews
            if cls._build_text(claim_review.textual_rating) is not None
            and SourceUrlHelper.is_http_url(claim_review.url)
        ]

    @classmethod
    def _build_fact_check(
        cls,
        google_claim: GoogleClaimModel,
        claim_text: str,
        claim_review: GoogleClaimReviewModel,
    ) -> FactCheckModel:
        """Build the fact check of one review; the dates are read by the model."""
        return FactCheckModel.model_validate(
            {
                "review_url": claim_review.url.strip(),
                "claim_text": claim_text,
                "claimant": cls._build_text(google_claim.claimant),
                "claim_date": google_claim.claim_date,
                "textual_rating": cls._build_text(claim_review.textual_rating),
                "publisher_name": cls._build_text(
                    claim_review.publisher.name if claim_review.publisher else None
                ),
                "review_date": claim_review.review_date,
                "language_code": cls._build_text(claim_review.language_code),
            }
        )

    @staticmethod
    def _build_text(api_text: str | None) -> str | None:
        """Collapse the whitespace of a text; None when nothing is left."""
        if not api_text:
            return None
        return " ".join(api_text.split()) or None

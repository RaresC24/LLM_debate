from collections.abc import Callable, Iterator
from datetime import date
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from pydantic import SecretStr

from arena.config.settings import HttpClientSettings
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.http_client import HttpClient
from arena.web.helper.google_fact_check_client import (
    GOOGLE_FACT_CHECK_MAX_PAGES,
    GOOGLE_FACT_CHECK_SEARCH_URL,
    GoogleFactCheckClient,
)
from arena.web.models.fact_check import FactCheckModel

SLEEP_PATH = "arena.helper.http_client.asyncio.sleep"
LOGGER_PATH = "arena.web.helper.google_fact_check_client.logger"
API_KEY = "fake-fact-check-key"
QUERY = "nuclear power deaths"
REVIEW_URL = "https://www.politifact.com/factchecks/2024/claim/"


def build_claim(
    text: str | None = "Nuclear power causes more deaths than solar.",
    claim_reviews: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "text": text,
        "claimant": "A blog",
        "claimDate": "2024-01-05T10:00:00Z",
        "claimReview": claim_reviews
        if claim_reviews is not None
        else [build_claim_review()],
    }


def build_claim_review(
    url: str = REVIEW_URL, textual_rating: str | None = "False"
) -> dict[str, Any]:
    return {
        "publisher": {"name": "PolitiFact", "site": "politifact.com"},
        "url": url,
        "title": "No, nuclear power doesn't kill more people than solar",
        "reviewDate": "2024-01-09T00:00:00Z",
        "textualRating": textual_rating,
        "languageCode": "en",
    }


def build_google_fact_check_client(
    handler: Callable[[httpx.Request], httpx.Response],
) -> GoogleFactCheckClient:
    http_client = HttpClient(
        HttpClientSettings(), transport=httpx.MockTransport(handler)
    )
    return GoogleFactCheckClient(http_client, SecretStr(API_KEY))


class TestGoogleFactCheckClient:
    @pytest.fixture(autouse=True)
    def sleep_mock(self) -> Iterator[AsyncMock]:
        with patch(SLEEP_PATH, new=AsyncMock()) as sleep_mock:
            yield sleep_mock

    @pytest.mark.asyncio
    async def test_find_fact_checks_returns_one_fact_check_per_review(self) -> None:
        sent_requests: list[httpx.Request] = []

        def answer(request: httpx.Request) -> httpx.Response:
            sent_requests.append(request)
            return httpx.Response(
                200,
                json={
                    "claims": [
                        build_claim(
                            claim_reviews=[
                                build_claim_review(),
                                build_claim_review("https://fullfact.org/x/", "Wrong"),
                            ]
                        )
                    ]
                },
            )

        fact_checks = await build_google_fact_check_client(answer).find_fact_checks(
            QUERY
        )

        assert fact_checks[0] == FactCheckModel(
            review_url=REVIEW_URL,
            claim_text="Nuclear power causes more deaths than solar.",
            claimant="A blog",
            claim_date=date(2024, 1, 5),
            textual_rating="False",
            publisher_name="PolitiFact",
            review_date=date(2024, 1, 9),
            language_code="en",
        )
        assert [fact_check.review_url for fact_check in fact_checks] == [
            REVIEW_URL,
            "https://fullfact.org/x/",
        ]
        assert fact_checks[1].textual_rating == "Wrong"
        sent_request = sent_requests[0]
        assert sent_request.url.path == "/v1alpha1/claims:search"
        assert dict(sent_request.url.params) == {
            "query": QUERY,
            "languageCode": "en",
            "pageSize": "50",
        }
        assert sent_request.headers["X-Goog-Api-Key"] == API_KEY
        assert API_KEY not in str(sent_request.url)

    @pytest.mark.asyncio
    async def test_find_fact_checks_follows_the_page_token(self) -> None:
        sent_page_tokens: list[str | None] = []

        def answer(request: httpx.Request) -> httpx.Response:
            page_token = request.url.params.get("pageToken")
            sent_page_tokens.append(page_token)
            if page_token is None:
                return httpx.Response(
                    200, json={"claims": [build_claim()], "nextPageToken": "page-2"}
                )
            return httpx.Response(
                200, json={"claims": [build_claim(text="Second claim")]}
            )

        fact_checks = await build_google_fact_check_client(answer).find_fact_checks(
            QUERY
        )

        assert sent_page_tokens == [None, "page-2"]
        assert [fact_check.claim_text for fact_check in fact_checks] == [
            "Nuclear power causes more deaths than solar.",
            "Second claim",
        ]

    @pytest.mark.asyncio
    async def test_find_fact_checks_stops_after_the_page_limit(self) -> None:
        sent_requests: list[httpx.Request] = []

        def answer(request: httpx.Request) -> httpx.Response:
            sent_requests.append(request)
            return httpx.Response(
                200, json={"claims": [build_claim()], "nextPageToken": "more"}
            )

        fact_checks = await build_google_fact_check_client(answer).find_fact_checks(
            QUERY
        )

        assert len(sent_requests) == GOOGLE_FACT_CHECK_MAX_PAGES
        assert len(fact_checks) == GOOGLE_FACT_CHECK_MAX_PAGES

    @pytest.mark.asyncio
    async def test_find_fact_checks_leaves_out_unrated_reviews_and_blank_claims(
        self,
    ) -> None:
        def answer(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "claims": [
                        build_claim(text="  "),
                        build_claim(text=None),
                        build_claim(
                            text="  Reactors   are\nsafe ",
                            claim_reviews=[
                                build_claim_review(textual_rating=None),
                                build_claim_review(textual_rating=" "),
                                build_claim_review(url=""),
                                build_claim_review(url="javascript:alert(1)"),
                                build_claim_review(textual_rating="Mostly true"),
                            ],
                        ),
                        {"text": "A claim nobody reviewed"},
                    ]
                },
            )

        fact_checks = await build_google_fact_check_client(answer).find_fact_checks(
            QUERY
        )

        assert [
            (fact_check.claim_text, fact_check.textual_rating)
            for fact_check in fact_checks
        ] == [("Reactors are safe", "Mostly true")]

    @pytest.mark.asyncio
    async def test_find_fact_checks_reads_an_answer_without_claims(self) -> None:
        def answer(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={})

        assert (
            await build_google_fact_check_client(answer).find_fact_checks(QUERY) == []
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "api_response",
        [
            httpx.Response(400, json={"error": {"message": "API key not valid."}}),
            httpx.Response(429, json={"error": {"message": "Quota exceeded."}}),
            httpx.Response(200, json={"claims": [{"claimReview": [{"url": None}]}]}),
            httpx.Response(200, text="not json"),
        ],
    )
    async def test_find_fact_checks_raises_when_the_api_fails(
        self, api_response: httpx.Response
    ) -> None:
        def answer(request: httpx.Request) -> httpx.Response:
            return api_response

        with pytest.raises(AppException) as error:
            await build_google_fact_check_client(answer).find_fact_checks(QUERY)

        assert error.value.error_code is AppErrorCode.FACT_CHECK_API_REQUEST_FAILED
        assert error.value.__cause__ is not None

    @pytest.mark.asyncio
    async def test_find_fact_checks_logs_a_failed_request_in_one_line(self) -> None:
        def answer(request: httpx.Request) -> httpx.Response:
            return httpx.Response(403, json={"error": {"message": "API disabled."}})

        with patch(LOGGER_PATH) as logger_mock, pytest.raises(AppException):
            await build_google_fact_check_client(answer).find_fact_checks(QUERY)

        logger_mock.error.assert_called_once()
        assert logger_mock.error.call_args.args[1:] == ("EXTERNAL_REQUEST_FAILED",)
        logger_mock.exception.assert_not_called()

    @pytest.mark.asyncio
    async def test_find_fact_checks_keeps_the_status_of_an_error_answer(
        self,
    ) -> None:
        def answer(request: httpx.Request) -> httpx.Response:
            return httpx.Response(403, json={"error": {"message": "API disabled."}})

        with pytest.raises(AppException) as error:
            await build_google_fact_check_client(answer).find_fact_checks(QUERY)

        assert error.value.details == [
            {"method": "GET", "url": GOOGLE_FACT_CHECK_SEARCH_URL, "status_code": 403}
        ]

import json
from datetime import date
from typing import Any

import pytest

from arena.web.helper.claim_review_parser import ClaimReviewParser
from arena.web.models.fact_check import FactCheckModel

SOURCE_URL = "https://www.politifact.com/factchecks/2024/claim/"


def build_claim_review(
    claim_reviewed: Any = "Nuclear power causes more deaths than solar.",
    review_rating: Any = None,
    **properties: Any,
) -> dict[str, Any]:
    return {
        "@context": "https://schema.org",
        "@type": "ClaimReview",
        "url": SOURCE_URL,
        "claimReviewed": claim_reviewed,
        "reviewRating": review_rating
        if review_rating is not None
        else {"@type": "Rating", "ratingValue": 1, "alternateName": "False"},
        **properties,
    }


def build_json_ld_page(*json_ld_documents: Any) -> str:
    scripts = "".join(
        f'<script type="application/ld+json">{json.dumps(json_ld_document)}</script>'
        for json_ld_document in json_ld_documents
    )
    return f"<html><head>{scripts}</head><body><p>Article</p></body></html>"


async def find_claim_texts(page_html: str) -> list[str]:
    fact_checks = await ClaimReviewParser().find_fact_checks(SOURCE_URL, page_html)
    return [fact_check.claim_text for fact_check in fact_checks]


class TestClaimReviewParser:
    @pytest.mark.asyncio
    async def test_find_fact_checks_reads_a_full_claim_review(self) -> None:
        page_html = build_json_ld_page(
            build_claim_review(
                author={"@type": "Organization", "name": "PolitiFact"},
                datePublished="2024-01-09",
                inLanguage="en",
                itemReviewed={
                    "@type": "Claim",
                    "author": {"@type": "Person", "name": "A blog"},
                    "datePublished": "2024-01-05T10:00:00-05:00",
                },
            )
        )

        fact_checks = await ClaimReviewParser().find_fact_checks(SOURCE_URL, page_html)

        assert fact_checks == [
            FactCheckModel(
                review_url=SOURCE_URL,
                claim_text="Nuclear power causes more deaths than solar.",
                claimant="A blog",
                claim_date=date(2024, 1, 5),
                textual_rating="False",
                publisher_name="PolitiFact",
                review_date=date(2024, 1, 9),
                language_code="en",
            )
        ]

    @pytest.mark.asyncio
    async def test_find_fact_checks_reads_graphs_lists_and_nested_objects(
        self,
    ) -> None:
        page_html = build_json_ld_page(
            {"@graph": [{"@type": "WebPage"}, build_claim_review("In a graph")]},
            [build_claim_review("In a list")],
            {
                "@type": "Article",
                "mainEntity": build_claim_review(
                    "Nested", **{"@type": ["ClaimReview"]}
                ),
            },
        )

        assert await find_claim_texts(page_html) == [
            "In a graph",
            "In a list",
            "Nested",
        ]

    @pytest.mark.asyncio
    async def test_find_fact_checks_skips_reviews_without_a_claim_or_rating(
        self,
    ) -> None:
        page_html = build_json_ld_page(
            build_claim_review(claim_reviewed="   "),
            build_claim_review(claim_reviewed={"text": "not a text"}),
            build_claim_review("No rating", review_rating={"ratingValue": 1}),
            build_claim_review(
                "Rated by name", review_rating={"name": "Pants on fire"}
            ),
        )

        fact_checks = await ClaimReviewParser().find_fact_checks(SOURCE_URL, page_html)

        assert [
            (fact_check.claim_text, fact_check.textual_rating)
            for fact_check in fact_checks
        ] == [("Rated by name", "Pants on fire")]

    @pytest.mark.asyncio
    async def test_find_fact_checks_skips_a_broken_block_and_reads_the_others(
        self,
    ) -> None:
        page_html = (
            '<script type="application/ld+json">{"@type": "ClaimReview",</script>'
            '<script type="application/ld+json">'
            + "[" * 100_000
            + "]" * 100_000
            + "</script>"
            + build_json_ld_page(build_claim_review("Readable"))
        )

        assert await find_claim_texts(page_html) == ["Readable"]

    @pytest.mark.asyncio
    async def test_find_fact_checks_reads_only_json_ld_scripts(self) -> None:
        other_json = json.dumps(build_claim_review())
        claim_review_json = json.dumps(build_claim_review("Typed with a charset"))
        page_html = (
            f'<script type="text/javascript">{other_json}</script>'
            f"<script>{other_json}</script>"
            '<SCRIPT TYPE="Application/LD+JSON; charset=utf-8">'
            f"{claim_review_json}</SCRIPT>"
        )

        assert await find_claim_texts(page_html) == ["Typed with a charset"]

    @pytest.mark.asyncio
    async def test_find_fact_checks_resolves_the_review_url_against_the_page(
        self,
    ) -> None:
        page_html = build_json_ld_page(
            build_claim_review("Relative", url="/factchecks/2024/other/"),
            build_claim_review("Without one", url=None),
            build_claim_review("Not a web address", url="javascript:alert(1)"),
        )

        fact_checks = await ClaimReviewParser().find_fact_checks(SOURCE_URL, page_html)

        assert [fact_check.review_url for fact_check in fact_checks] == [
            "https://www.politifact.com/factchecks/2024/other/",
            SOURCE_URL,
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("author", "publisher_name"),
        [
            ("  Full   Fact ", "Full Fact"),
            ([{"name": "Lead Stories"}, {"name": "Other"}], "Lead Stories"),
            ({"url": "https://fullfact.org"}, None),
            (42, None),
        ],
    )
    async def test_find_fact_checks_reads_a_name_given_as_text_object_or_list(
        self, author: Any, publisher_name: str | None
    ) -> None:
        page_html = build_json_ld_page(build_claim_review(author=author))

        fact_checks = await ClaimReviewParser().find_fact_checks(SOURCE_URL, page_html)

        assert fact_checks[0].publisher_name == publisher_name

    @pytest.mark.asyncio
    async def test_find_fact_checks_returns_nothing_for_a_page_without_markup(
        self,
    ) -> None:
        assert await find_claim_texts("<html><body>No markup</body></html>") == []

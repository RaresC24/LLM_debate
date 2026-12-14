import asyncio
import json
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin

from arena.config.logging import get_logger
from arena.web.helper.source_url_helper import SourceUrlHelper
from arena.web.models.fact_check import FactCheckModel

logger = get_logger(__name__)

CLAIM_REVIEW_TYPE = "ClaimReview"
JSON_LD_MEDIA_TYPE = "application/ld+json"
JSON_LD_SCRIPT_TAG = "script"


class ClaimReviewParser:
    """
    Reads the fact checks a page publishes as schema.org `ClaimReview` markup: the
    JSON-LD block fact-checking sites put in their pages for search engines.

    Parsing is CPU work, so it runs in a worker thread. Holds no state.
    """

    async def find_fact_checks(
        self, source_url: str, page_html: str
    ) -> list[FactCheckModel]:
        """
        Find every `ClaimReview` of a page, in `@graph` lists and nested objects
        too.

        A review without the claim, the textual rating or an http(s) URL is left
        out, and so is a JSON-LD block that isn't valid JSON. A review's URL is
        resolved against the page's, which a review without one gets.

        :param source_url: URL the page was read from
        :param page_html: The page's HTML
        :return: The fact checks, in page order; empty when the page has none
        """
        fact_checks = await asyncio.to_thread(
            self._find_fact_checks_blocking, source_url, page_html
        )
        logger.debug("Found {} fact checks on {}", len(fact_checks), source_url)
        return fact_checks

    @classmethod
    def _find_fact_checks_blocking(
        cls, source_url: str, page_html: str
    ) -> list[FactCheckModel]:
        """Parse the page's JSON-LD blocks, blocking the calling thread."""
        fact_checks: list[FactCheckModel] = []
        for json_ld_text in _JsonLdScriptCollector.list_json_ld_texts(page_html):
            try:
                json_ld_document = json.loads(json_ld_text)
            except (json.JSONDecodeError, RecursionError):
                logger.exception("Skipped a JSON-LD block of {}", source_url)
                continue
            for claim_review in cls._list_claim_reviews(json_ld_document):
                fact_check = cls._build_fact_check(source_url, claim_review)
                if fact_check is not None:
                    fact_checks.append(fact_check)
        return fact_checks

    @classmethod
    def _list_claim_reviews(cls, json_ld_document: Any) -> list[dict[str, Any]]:
        """
        Walk a JSON-LD document in order and collect its `ClaimReview` objects.

        The walk keeps its own stack, so a deeply nested document can't exhaust
        the interpreter's.
        """
        claim_reviews: list[dict[str, Any]] = []
        pending_values: list[Any] = [json_ld_document]
        while pending_values:
            json_ld_value = pending_values.pop()
            if isinstance(json_ld_value, list):
                pending_values.extend(reversed(json_ld_value))
            elif isinstance(json_ld_value, dict):
                if cls._is_claim_review(json_ld_value):
                    claim_reviews.append(json_ld_value)
                else:
                    pending_values.extend(reversed(list(json_ld_value.values())))
        return claim_reviews

    @staticmethod
    def _is_claim_review(json_ld_object: dict[str, Any]) -> bool:
        """Return whether an object's `@type` is, or lists, `ClaimReview`."""
        json_ld_type = json_ld_object.get("@type")
        if isinstance(json_ld_type, list):
            return CLAIM_REVIEW_TYPE in json_ld_type
        return json_ld_type == CLAIM_REVIEW_TYPE

    @classmethod
    def _build_fact_check(
        cls, source_url: str, claim_review: dict[str, Any]
    ) -> FactCheckModel | None:
        """
        Build the fact check of a review; None without a claim, a rating or an
        http(s) URL.
        """
        claim_text = cls._build_text(claim_review.get("claimReviewed"))
        review_rating = cls._find_object(claim_review.get("reviewRating")) or {}
        textual_rating = cls._build_text(
            review_rating.get("alternateName")
        ) or cls._build_text(review_rating.get("name"))
        review_url = urljoin(source_url, cls._build_text(claim_review.get("url")) or "")
        if (
            claim_text is None
            or textual_rating is None
            or not SourceUrlHelper.is_http_url(review_url)
        ):
            logger.debug(
                "Skipped a ClaimReview of {}: no claim, rating or URL", source_url
            )
            return None
        item_reviewed = cls._find_object(claim_review.get("itemReviewed")) or {}
        return FactCheckModel.model_validate(
            {
                "review_url": review_url,
                "claim_text": claim_text,
                "claimant": cls._build_name(item_reviewed.get("author")),
                "claim_date": cls._build_text(item_reviewed.get("datePublished")),
                "textual_rating": textual_rating,
                "publisher_name": cls._build_name(claim_review.get("author")),
                "review_date": cls._build_text(claim_review.get("datePublished")),
                "language_code": cls._build_text(claim_review.get("inLanguage")),
            }
        )

    @classmethod
    def _build_name(cls, json_ld_value: Any) -> str | None:
        """Return the name of a person or organisation, given as text or object."""
        if isinstance(json_ld_value, str):
            return cls._build_text(json_ld_value)
        json_ld_object = cls._find_object(json_ld_value)
        return cls._build_text(json_ld_object.get("name")) if json_ld_object else None

    @staticmethod
    def _find_object(json_ld_value: Any) -> dict[str, Any] | None:
        """Return a value that is an object, or the first object of a list."""
        if isinstance(json_ld_value, list):
            json_ld_value = next(
                (
                    json_ld_item
                    for json_ld_item in json_ld_value
                    if isinstance(json_ld_item, dict)
                ),
                None,
            )
        return json_ld_value if isinstance(json_ld_value, dict) else None

    @staticmethod
    def _build_text(json_ld_value: Any) -> str | None:
        """Collapse the whitespace of a text value; None for anything else."""
        if not isinstance(json_ld_value, str):
            return None
        return " ".join(json_ld_value.split()) or None


class _JsonLdScriptCollector(HTMLParser):
    """Collects the text of a page's `<script type="application/ld+json">` tags."""

    def __init__(self) -> None:
        """Start with no script open and no text collected."""
        super().__init__()
        self._json_ld_texts: list[str] = []
        self._open_script_parts: list[str] | None = None

    @classmethod
    def list_json_ld_texts(cls, page_html: str) -> list[str]:
        """
        Return the text of every JSON-LD script of a page, in page order.

        :param page_html: The page's HTML
        :return: The scripts' texts
        """
        json_ld_script_collector = cls()
        json_ld_script_collector.feed(page_html)
        json_ld_script_collector.close()
        return json_ld_script_collector._json_ld_texts

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Start collecting at a JSON-LD script tag."""
        script_type = dict(attrs).get("type") or ""
        if (
            tag == JSON_LD_SCRIPT_TAG
            and script_type.split(";")[0].strip().lower() == JSON_LD_MEDIA_TYPE
        ):
            self._open_script_parts = []

    def handle_data(self, data: str) -> None:
        """Keep the text inside an open JSON-LD script."""
        if self._open_script_parts is not None:
            self._open_script_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        """Finish the open JSON-LD script at its end tag."""
        if tag == JSON_LD_SCRIPT_TAG and self._open_script_parts is not None:
            self._json_ld_texts.append("".join(self._open_script_parts))
            self._open_script_parts = None

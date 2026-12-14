import pytest

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.models.claim import ClaimKind
from arena.services.fake_debate_tools import (
    FAKE_MOTION_ID,
    FakeClaimExtractor,
    build_fake_debate_tool_backends,
    count_shared_words,
    split_sentences,
)

FLAMANVILLE_URL = "https://example.org/web/flamanville-3"


class TestTextHelpers:
    def test_split_sentences_splits_after_each_sentence_end(self) -> None:
        assert split_sentences("One. Two? Three!  ") == ["One.", "Two?", "Three!"]

    def test_count_shared_words_ignores_case_and_short_words(self) -> None:
        assert count_shared_words("The French grid", "the FRENCH power grid") == 2


class TestFakeClaimExtractor:
    @pytest.mark.asyncio
    async def test_drops_opinions_and_puts_predictions_last(self) -> None:
        claims = await FakeClaimExtractor().extract(
            "t1",
            "Nuclear will dominate the grid by 2040. I think we should build more. "
            "According to the IEA, nuclear is the second largest low-carbon source.",
        )

        assert [(claim.kind, claim.priority) for claim in claims] == [
            (ClaimKind.FACTUAL, 1),
            (ClaimKind.PREDICTION, 3),
        ]
        assert claims[0].named_source == "According to the IEA"
        assert [claim.claim_id for claim in claims] == ["t1-c1", "t1-c2"]

    @pytest.mark.asyncio
    async def test_keeps_at_most_four_claims(self) -> None:
        text = " ".join(
            f"Plant {number} produced {number}0 TWh." for number in range(6)
        )

        claims = await FakeClaimExtractor().extract("t2", text)

        assert len(claims) == 4


class TestFakeBackends:
    @pytest.mark.asyncio
    async def test_ingesting_twice_changes_nothing_the_second_time(self) -> None:
        backends = build_fake_debate_tool_backends()

        first = await backends.page_ingester.ingest(FLAMANVILLE_URL, FAKE_MOTION_ID)
        second = await backends.page_ingester.ingest(FLAMANVILLE_URL, FAKE_MOTION_ID)
        evidence = await backends.evidence_retriever.retrieve(
            "Flamanville reactor connected grid", FAKE_MOTION_ID, 10
        )

        assert (first.already_ingested, second.already_ingested) == (False, True)
        assert len([item for item in evidence if item.url == FLAMANVILLE_URL]) == 2

    @pytest.mark.asyncio
    async def test_each_set_of_fakes_keeps_its_own_ingested_pages(self) -> None:
        ingesting_backends = build_fake_debate_tool_backends()
        other_backends = build_fake_debate_tool_backends()

        await ingesting_backends.page_ingester.ingest(FLAMANVILLE_URL, FAKE_MOTION_ID)
        evidence = await other_backends.evidence_retriever.retrieve(
            "Flamanville reactor grid", FAKE_MOTION_ID, 10
        )

        assert evidence == []

    @pytest.mark.asyncio
    async def test_retrieve_finds_nothing_for_an_unknown_motion(self) -> None:
        backends = build_fake_debate_tool_backends()

        evidence = await backends.evidence_retriever.retrieve(
            "France nuclear electricity", "unknown-motion", 5
        )

        assert evidence == []

    @pytest.mark.asyncio
    async def test_ingest_raises_page_not_found_for_an_unknown_page(self) -> None:
        backends = build_fake_debate_tool_backends()

        with pytest.raises(AppException) as error:
            await backends.page_ingester.ingest(
                "https://example.org/missing", FAKE_MOTION_ID
            )

        assert error.value.error_code == AppErrorCode.PAGE_NOT_FOUND

    @pytest.mark.asyncio
    async def test_reading_an_unknown_debate_raises_debate_not_found(self) -> None:
        backends = build_fake_debate_tool_backends()

        with pytest.raises(AppException) as error:
            await backends.transcript_reader.read("missing")

        assert error.value.error_code == AppErrorCode.DEBATE_NOT_FOUND

from dataclasses import dataclass
from typing import Protocol

from arena.models.claim import ClaimModel
from arena.models.evidence import (
    EvidenceModel,
    FactCheckModel,
    IngestResponseModel,
    PageModel,
    SearchResultModel,
)
from arena.models.transcript import TranscriptModel


class EvidenceRetriever(Protocol):
    """Searches the local evidence store of a motion (P2)."""

    async def retrieve(
        self, query: str, motion_id: str, max_results: int
    ) -> list[EvidenceModel]:
        """
        :param query: What to look for, e.g. a claim or a rewritten query
        :param motion_id: Motion whose evidence is searched
        :param max_results: Most passages to return
        :return: The best passages, best first; empty when nothing matches
        """
        ...


class FactCheckSearcher(Protocol):
    """Searches the archive of published fact checks (P2)."""

    async def lookup(self, claim: str, max_results: int) -> list[FactCheckModel]:
        """
        :param claim: The claim to find fact checks of
        :param max_results: Most fact checks to return
        :return: The closest fact checks, best first; empty when none is close
        """
        ...


class WebSearcher(Protocol):
    """Searches the web (P1)."""

    async def search(self, query: str, max_results: int) -> list[SearchResultModel]:
        """
        :param query: The search query
        :param max_results: Most results to return
        :return: The results, best first
        """
        ...


class PageFetcher(Protocol):
    """Downloads a page and keeps its main text (P1)."""

    async def fetch(self, url: str) -> PageModel:
        """
        :param url: Address of the page
        :return: The page's readable text
        :raises AppException: PAGE_NOT_FOUND when the page can't be read
        """
        ...


class PageIngester(Protocol):
    """Adds a page to the evidence store of a motion (P2)."""

    async def ingest(self, url: str, motion_id: str) -> IngestResponseModel:
        """
        :param url: Address of the page
        :param motion_id: Motion whose evidence the page joins
        :return: How many passages were stored
        :raises AppException: PAGE_NOT_FOUND when the page can't be read
        """
        ...


class ClaimExtractor(Protocol):
    """Finds the checkable claims of a debate turn (P4)."""

    async def extract(self, turn_id: str, text: str) -> list[ClaimModel]:
        """
        :param turn_id: Id of the turn, which the claim ids start with
        :param text: What the debater said
        :return: At most 4 claims, most checkable first; opinions are dropped
        """
        ...


class TranscriptReader(Protocol):
    """Reads what was said in a debate, as the orchestrator recorded it (P5)."""

    async def read(self, debate_id: str) -> TranscriptModel:
        """
        :param debate_id: Id of the debate
        :return: The debate's transcript so far
        :raises AppException: DEBATE_NOT_FOUND when there is no such debate
        """
        ...


@dataclass(frozen=True)
class DebateToolBackends:
    """
    The code behind each debate tool. The MCP server only reaches other parts of the
    system through these, so a fake is swapped for the real one in one place.
    """

    evidence_retriever: EvidenceRetriever
    factcheck_searcher: FactCheckSearcher
    web_searcher: WebSearcher
    page_fetcher: PageFetcher
    page_ingester: PageIngester
    claim_extractor: ClaimExtractor
    transcript_reader: TranscriptReader

import asyncio
import hashlib
import html
import re
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from string import Template

from arena.config.logging import get_logger
from arena.config.settings import LlmSettings
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.json_lines_file_helper import JsonLinesFileHelper
from arena.helper.llm_client import LlmClient
from arena.models.llm import LlmMessageModel, LlmMessageRole
from arena.models.motion import DebateSide, MotionModel
from arena.web.helper.source_url_helper import SourceUrlHelper
from arena.web.models.page import PageModel
from arena.web.models.research import (
    ResearchEvidenceModel,
    ResearchQueriesModel,
    ResearchSummaryModel,
)
from arena.web.models.search import SearchProviderName, SearchResultModel
from arena.web.services.page import PageService
from arena.web.services.search import SearchService

logger = get_logger(__name__)

RESEARCH_QUERIES_PER_SIDE = 3
RESEARCH_RESULTS_PER_QUERY = 5
RESEARCH_MAX_PARALLEL_FETCHES = 4
# Fixed, so the same motion gets the same queries from the same model.
RESEARCH_QUERIES_TEMPERATURE = 0.0
RESEARCH_QUERIES_SEED = 20241205
RESEARCH_PROMPTS_PACKAGE = "arena.web.prompts"
RESEARCH_QUERIES_PROMPT_FILE = "research_queries.md"
RESEARCH_DIRECTORY = Path("data/research")
RESEARCH_FILE_SUFFIX = ".jsonl"
RESEARCH_SLUG_MAX_CHARS = 80
RESEARCH_SLUG_SEPARATOR_PATTERN = re.compile(r"[^a-z0-9]+")


@dataclass
class _ResearchCandidate:
    """A page some searches found, with the sides whose queries found it."""

    search_result: SearchResultModel
    query: str
    debate_sides: list[DebateSide]


@dataclass
class _ResearchTally:
    """The counts of one research run, for its summary."""

    query_count: int = 0
    failed_search_count: int = 0
    failed_page_count: int = 0
    duplicate_text_count: int = 0


class ResearchService:
    """
    The research before a debate: a model writes PRO and CON search queries for a
    motion, the pages they find are fetched, deduplicated and written to a
    JSON-lines file for the evidence store. Stateless.
    """

    def __init__(
        self,
        llm_settings: LlmSettings,
        llm_client: LlmClient,
        search_service: SearchService,
        page_service: PageService,
        json_lines_file_helper: JsonLinesFileHelper,
    ) -> None:
        """
        :param llm_settings: Which model writes the queries
        :param llm_client: Client that asks the model
        :param search_service: Searches the web, through the web cache
        :param page_service: Fetches the pages, through the web cache
        :param json_lines_file_helper: Writes the research file
        """
        self._llm_settings = llm_settings
        self._llm_client = llm_client
        self._search_service = search_service
        self._page_service = page_service
        self._json_lines_file_helper = json_lines_file_helper

    async def collect_research_evidence(
        self,
        motion_model: MotionModel,
        search_provider_names: Sequence[SearchProviderName] = (),
        research_file: Path | None = None,
    ) -> ResearchSummaryModel:
        """
        Research a motion and write the evidence found to a JSON-lines file.

        A search or a page that fails is logged, counted and skipped. Pages are kept
        once per URL (without tracking parameters) and once per text, with the sides
        of every query that found them. A run that reads no page writes nothing, so
        an older file of the motion is kept.

        :param motion_model: Motion to research
        :param search_provider_names: Providers to search, in order; empty uses the
            configured ones
        :param research_file: File to write; None writes
            `data/research/<motion-slug>.jsonl`
        :return: What was found and where it was written
        :raises AppException: LLM_OUTPUT_INVALID when the model writes no valid
            queries; EXTERNAL_SERVICE_UNREACHABLE or EXTERNAL_REQUEST_FAILED when
            the model server can't answer; RESEARCH_EVIDENCE_NOT_FOUND when no page
            could be read; DATA_FILE_WRITE_FAILED when the file can't be written
        """
        research_tally = _ResearchTally()
        research_queries = await self._find_research_queries(motion_model)
        research_candidates = await self._list_research_candidates(
            research_queries, search_provider_names, research_tally
        )
        page_models = await self._fetch_candidate_pages(
            research_candidates, research_tally
        )
        research_evidence = self._build_research_evidence(
            motion_model, research_candidates, page_models, research_tally
        )
        self._raise_when_no_evidence(motion_model, research_evidence, research_tally)
        research_file = research_file or self.build_research_file(motion_model)
        await self._json_lines_file_helper.write_json_lines(
            research_file, research_evidence
        )
        return self._build_research_summary(
            motion_model,
            research_file,
            research_candidates,
            research_evidence,
            research_tally,
        )

    @staticmethod
    def build_research_file(motion_model: MotionModel) -> Path:
        """
        Build the default research file of a motion, named after its text.

        :param motion_model: Motion that is researched
        :return: `data/research/<motion-slug>.jsonl`, relative to the working folder
        """
        motion_slug = (
            RESEARCH_SLUG_SEPARATOR_PATTERN.sub("-", motion_model.motion_text.lower())
            .strip("-")[:RESEARCH_SLUG_MAX_CHARS]
            .rstrip("-")
        )
        return RESEARCH_DIRECTORY / (
            (motion_slug or str(motion_model.motion_id)) + RESEARCH_FILE_SUFFIX
        )

    async def _find_research_queries(
        self, motion_model: MotionModel
    ) -> ResearchQueriesModel:
        """Ask the model for PRO and CON queries, with the motion marked as data."""
        prompt_template = await asyncio.to_thread(self._load_prompt_blocking)
        research_queries = await self._llm_client.complete_structured(
            ResearchQueriesModel,
            self._llm_settings.research_model_name,
            [
                LlmMessageModel(
                    role=LlmMessageRole.SYSTEM,
                    content=Template(prompt_template).substitute(
                        query_count=RESEARCH_QUERIES_PER_SIDE
                    ),
                ),
                LlmMessageModel(
                    role=LlmMessageRole.USER,
                    # Escaped, so a motion can't close the tag that marks it as data.
                    content=f"<motion>{html.escape(motion_model.motion_text)}</motion>",
                ),
            ],
            temperature=RESEARCH_QUERIES_TEMPERATURE,
            seed=RESEARCH_QUERIES_SEED,
        )
        logger.info(
            "Model wrote {} PRO and {} CON queries for motion {}",
            len(research_queries.pro_queries),
            len(research_queries.con_queries),
            motion_model.motion_id,
        )
        return research_queries

    async def _list_research_candidates(
        self,
        research_queries: ResearchQueriesModel,
        search_provider_names: Sequence[SearchProviderName],
        research_tally: _ResearchTally,
    ) -> list[_ResearchCandidate]:
        """Search every query in turn; a page found twice keeps both sides."""
        candidates_by_dedupe_key: dict[str, _ResearchCandidate] = {}
        for debate_side, query in self._list_side_queries(research_queries):
            research_tally.query_count += 1
            search_results = await self._find_search_results_or_none(
                query, search_provider_names
            )
            if search_results is None:
                research_tally.failed_search_count += 1
                continue
            for search_result in search_results:
                dedupe_key = SourceUrlHelper.build_dedupe_key(search_result.source_url)
                research_candidate = candidates_by_dedupe_key.setdefault(
                    dedupe_key, _ResearchCandidate(search_result, query, [])
                )
                if debate_side not in research_candidate.debate_sides:
                    research_candidate.debate_sides.append(debate_side)
        return list(candidates_by_dedupe_key.values())

    async def _find_search_results_or_none(
        self, query: str, search_provider_names: Sequence[SearchProviderName]
    ) -> list[SearchResultModel] | None:
        """Search one query; None when the search fails."""
        try:
            return await self._search_service.find_search_results(
                query, RESEARCH_RESULTS_PER_QUERY, search_provider_names
            )
        except AppException as error:
            # The cause was logged where it was raised.
            logger.warning(
                "Skipped the search {!r}: it failed with {}",
                query,
                error.error_code.name,
            )
            return None

    async def _fetch_candidate_pages(
        self,
        research_candidates: Sequence[_ResearchCandidate],
        research_tally: _ResearchTally,
    ) -> list[PageModel | None]:
        """Fetch every candidate, a few at a time; None for a page that failed."""
        fetch_semaphore = asyncio.Semaphore(RESEARCH_MAX_PARALLEL_FETCHES)
        page_models = await asyncio.gather(
            *(
                self._fetch_page_or_none(
                    research_candidate.search_result.source_url, fetch_semaphore
                )
                for research_candidate in research_candidates
            )
        )
        research_tally.failed_page_count = page_models.count(None)
        return list(page_models)

    async def _fetch_page_or_none(
        self, source_url: str, fetch_semaphore: asyncio.Semaphore
    ) -> PageModel | None:
        """Fetch one page once a fetch slot is free; None when it fails."""
        async with fetch_semaphore:
            try:
                return await self._page_service.fetch_page(source_url)
            except AppException as error:
                # The cause was logged where it was raised.
                logger.warning(
                    "Skipped {}: fetching the page failed with {}",
                    source_url,
                    error.error_code.name,
                )
                return None

    def _build_research_evidence(
        self,
        motion_model: MotionModel,
        research_candidates: Sequence[_ResearchCandidate],
        page_models: Sequence[PageModel | None],
        research_tally: _ResearchTally,
    ) -> list[ResearchEvidenceModel]:
        """Turn the fetched pages into evidence, keeping one page per text."""
        evidence_by_text_hash: dict[str, ResearchEvidenceModel] = {}
        for research_candidate, page_model in zip(
            research_candidates, page_models, strict=True
        ):
            if page_model is None:
                continue
            text_hash = self._build_text_hash(page_model.text)
            kept_evidence_model = evidence_by_text_hash.get(text_hash)
            if kept_evidence_model is None:
                evidence_by_text_hash[text_hash] = self._build_evidence(
                    motion_model, research_candidate, page_model
                )
                continue
            research_tally.duplicate_text_count += 1
            evidence_by_text_hash[text_hash] = kept_evidence_model.model_copy(
                update={
                    "debate_sides": self._merge_debate_sides(
                        kept_evidence_model.debate_sides,
                        research_candidate.debate_sides,
                    )
                }
            )
        return list(evidence_by_text_hash.values())

    @staticmethod
    def _raise_when_no_evidence(
        motion_model: MotionModel,
        research_evidence: Sequence[ResearchEvidenceModel],
        research_tally: _ResearchTally,
    ) -> None:
        """Raise when no page could be read, before an older file is replaced."""
        if research_evidence:
            return
        logger.error(
            "Research of motion {} read no page: {} of {} searches failed, {} pages "
            "failed",
            motion_model.motion_id,
            research_tally.failed_search_count,
            research_tally.query_count,
            research_tally.failed_page_count,
        )
        raise AppException(
            AppErrorCode.RESEARCH_EVIDENCE_NOT_FOUND,
            details=[{"motion_id": str(motion_model.motion_id)}],
        )

    @staticmethod
    def _build_evidence(
        motion_model: MotionModel,
        research_candidate: _ResearchCandidate,
        page_model: PageModel,
    ) -> ResearchEvidenceModel:
        """Build one line of the research file from a page and how it was found."""
        return ResearchEvidenceModel(
            motion_id=motion_model.motion_id,
            debate_sides=research_candidate.debate_sides,
            query=research_candidate.query,
            provider_name=research_candidate.search_result.provider_name,
            source_url=page_model.source_url,
            title=page_model.title,
            text=page_model.text,
            published_on=page_model.published_on,
            fetched_at=page_model.fetched_at,
        )

    @staticmethod
    def _build_research_summary(
        motion_model: MotionModel,
        research_file: Path,
        research_candidates: Sequence[_ResearchCandidate],
        research_evidence: Sequence[ResearchEvidenceModel],
        research_tally: _ResearchTally,
    ) -> ResearchSummaryModel:
        """Build the run's summary from its counts."""
        return ResearchSummaryModel(
            motion_id=motion_model.motion_id,
            research_file=research_file,
            query_count=research_tally.query_count,
            failed_search_count=research_tally.failed_search_count,
            page_count=len(research_candidates),
            failed_page_count=research_tally.failed_page_count,
            duplicate_text_count=research_tally.duplicate_text_count,
            evidence_count=len(research_evidence),
        )

    @staticmethod
    def _list_side_queries(
        research_queries: ResearchQueriesModel,
    ) -> list[tuple[DebateSide, str]]:
        """List every query with its side, PRO first."""
        return [(DebateSide.PRO, query) for query in research_queries.pro_queries] + [
            (DebateSide.CON, query) for query in research_queries.con_queries
        ]

    @staticmethod
    def _merge_debate_sides(
        debate_sides: Sequence[DebateSide], other_debate_sides: Sequence[DebateSide]
    ) -> list[DebateSide]:
        """Return the sides of both lists, PRO first."""
        return [
            debate_side
            for debate_side in DebateSide
            if debate_side in debate_sides or debate_side in other_debate_sides
        ]

    @staticmethod
    def _build_text_hash(text: str) -> str:
        """Hash a page's text with case and whitespace ignored, to spot mirrors."""
        return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()

    @staticmethod
    def _load_prompt_blocking() -> str:
        """Read the query-writing prompt shipped with the package."""
        return (
            resources.files(RESEARCH_PROMPTS_PACKAGE)
            .joinpath(RESEARCH_QUERIES_PROMPT_FILE)
            .read_text(encoding="utf-8")
        )

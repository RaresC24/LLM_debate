import asyncio
import html
from collections.abc import Sequence
from importlib import resources
from pathlib import Path

from arena.config.logging import get_logger
from arena.config.settings import LlmSettings
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.json_lines_file_helper import JsonLinesFileHelper
from arena.helper.llm_client import LlmClient
from arena.models.llm import LlmMessageModel, LlmMessageRole
from arena.models.motion import DebateSide, KeyPointModel, MotionKeyPointsModel
from arena.rag.models import Evidence, Method, SearchFilters, SearchRequest
from arena.rag.retrieve import Retrieval
from arena.web.models.research_coverage import (
    KeyPointCoverageAnswerModel,
    KeyPointCoverageModel,
    ResearchCoverageSummaryModel,
)

logger = get_logger(__name__)

RESEARCH_COVERAGE_PASSAGE_COUNT = 5
# Fixed, so the same passages get the same answer from the same model.
RESEARCH_COVERAGE_TEMPERATURE = 0.0
RESEARCH_COVERAGE_SEED = 20241205
RESEARCH_COVERAGE_PROMPTS_PACKAGE = "arena.web.prompts"
RESEARCH_COVERAGE_PROMPT_FILE = "key_point_coverage.md"


class ResearchCoverageService:
    """
    Golden set G5's metric: how many of each motion's key points the evidence that
    research found covers, searched the way the verifier searches it. Stateless.
    """

    def __init__(
        self,
        llm_settings: LlmSettings,
        llm_client: LlmClient,
        rag_retrieval: Retrieval,
        retrieval_method: Method,
        json_lines_file_helper: JsonLinesFileHelper,
    ) -> None:
        """
        :param llm_settings: Which model answers whether a key point is covered
        :param llm_client: Client that asks the model
        :param rag_retrieval: Searches the evidence store
        :param retrieval_method: How to search it: the verifier's method
        :param json_lines_file_helper: Reads golden set G5 and writes the results
        """
        self._llm_settings = llm_settings
        self._llm_client = llm_client
        self._rag_retrieval = rag_retrieval
        self._retrieval_method = retrieval_method
        self._json_lines_file_helper = json_lines_file_helper

    async def measure_research_coverage(
        self, g5_file: Path, coverage_file: Path
    ) -> ResearchCoverageSummaryModel:
        """
        Measure which key points of each G5 motion the evidence store covers, and
        write every key point's result to a JSON-lines file.

        Each key point's text is searched in the motion's evidence; the model then
        answers whether the passages found cover it. A key point the search finds no
        passage for is not covered, and a motion none of whose key points finds a
        passage has no evidence in the store: it is logged and skipped.

        :param g5_file: Golden set G5, a motion with its key points per line
        :param coverage_file: File to write, one key point per line
        :return: The totals per side, and where the results were written
        :raises AppException: DATA_FILE_UNREADABLE when G5 can't be read;
            RESEARCH_COVERAGE_EVIDENCE_NOT_FOUND when no motion has evidence;
            LLM_OUTPUT_INVALID when the model gives no valid answer;
            EXTERNAL_SERVICE_UNREACHABLE or EXTERNAL_REQUEST_FAILED when the model
            server can't answer; DATA_FILE_WRITE_FAILED when the file can't be
            written
        """
        motion_key_points_models = await self._json_lines_file_helper.read_json_lines(
            g5_file, MotionKeyPointsModel
        )
        prompt = await asyncio.to_thread(self._load_prompt_blocking)
        key_point_coverages: list[KeyPointCoverageModel] = []
        motion_count = 0
        for motion_key_points_model in motion_key_points_models:
            motion_key_point_coverages = await self._find_key_point_coverages(
                prompt, motion_key_points_model
            )
            if motion_key_point_coverages is not None:
                motion_count += 1
                key_point_coverages.extend(motion_key_point_coverages)
        self._raise_when_no_motion_has_evidence(
            motion_count, len(motion_key_points_models)
        )
        await self._json_lines_file_helper.write_json_lines(
            coverage_file, key_point_coverages
        )
        return self._build_summary(
            coverage_file,
            motion_count,
            len(motion_key_points_models) - motion_count,
            key_point_coverages,
        )

    async def _find_key_point_coverages(
        self, prompt: str, motion_key_points_model: MotionKeyPointsModel
    ) -> list[KeyPointCoverageModel] | None:
        """Search every key point of a motion and judge it; None without evidence."""
        passages_by_key_point = [
            await self._find_passages(motion_key_points_model, key_point_model)
            for key_point_model in motion_key_points_model.key_points
        ]
        if not any(passages_by_key_point):
            logger.warning(
                "Skipped motion {}: the evidence store has no evidence for it",
                motion_key_points_model.motion_id,
            )
            return None
        key_point_coverages = [
            await self._build_key_point_coverage(
                prompt, motion_key_points_model, key_point_model, passages
            )
            for key_point_model, passages in zip(
                motion_key_points_model.key_points, passages_by_key_point, strict=True
            )
        ]
        self._log_motion_coverage(motion_key_points_model, key_point_coverages)
        return key_point_coverages

    async def _find_passages(
        self,
        motion_key_points_model: MotionKeyPointsModel,
        key_point_model: KeyPointModel,
    ) -> list[Evidence]:
        """Search the motion's evidence for a key point, as the verifier would."""
        search_result = await self._rag_retrieval.search(
            SearchRequest(
                query=key_point_model.key_point_text,
                method=self._retrieval_method,
                limit=RESEARCH_COVERAGE_PASSAGE_COUNT,
                filters=SearchFilters(motion=str(motion_key_points_model.motion_id)),
            )
        )
        return search_result.evidence

    async def _build_key_point_coverage(
        self,
        prompt: str,
        motion_key_points_model: MotionKeyPointsModel,
        key_point_model: KeyPointModel,
        passages: Sequence[Evidence],
    ) -> KeyPointCoverageModel:
        """Judge one key point: not covered without passages, else ask the model."""
        is_covered = (
            bool(passages)
            and (
                await self._find_coverage_answer(
                    prompt, motion_key_points_model, key_point_model, passages
                )
            ).is_covered
        )
        return KeyPointCoverageModel(
            motion_id=motion_key_points_model.motion_id,
            key_point_id=key_point_model.key_point_id,
            key_point_text=key_point_model.key_point_text,
            debate_side=key_point_model.debate_side,
            is_covered=is_covered,
            source_urls=[passage.url for passage in passages],
        )

    async def _find_coverage_answer(
        self,
        prompt: str,
        motion_key_points_model: MotionKeyPointsModel,
        key_point_model: KeyPointModel,
        passages: Sequence[Evidence],
    ) -> KeyPointCoverageAnswerModel:
        """Ask the model whether the passages cover the key point."""
        return await self._llm_client.complete_structured(
            KeyPointCoverageAnswerModel,
            self._llm_settings.research_model_name,
            [
                LlmMessageModel(role=LlmMessageRole.SYSTEM, content=prompt),
                LlmMessageModel(
                    role=LlmMessageRole.USER,
                    content=self._build_coverage_question(
                        motion_key_points_model, key_point_model, passages
                    ),
                ),
            ],
            temperature=RESEARCH_COVERAGE_TEMPERATURE,
            seed=RESEARCH_COVERAGE_SEED,
        )

    @staticmethod
    def _build_coverage_question(
        motion_key_points_model: MotionKeyPointsModel,
        key_point_model: KeyPointModel,
        passages: Sequence[Evidence],
    ) -> str:
        """Mark the motion, key point and passages as data, escaped against tags."""
        passage_blocks = [
            f'<passage number="{passage_number}" '
            f'source_url="{html.escape(passage.url)}">'
            f"{html.escape(passage.text)}</passage>"
            for passage_number, passage in enumerate(passages, start=1)
        ]
        return "\n".join(
            [
                f"<motion>{html.escape(motion_key_points_model.motion_text)}</motion>",
                f'<key_point side="{key_point_model.debate_side.value}">'
                f"{html.escape(key_point_model.key_point_text)}</key_point>",
                *passage_blocks,
            ]
        )

    @classmethod
    def _log_motion_coverage(
        cls,
        motion_key_points_model: MotionKeyPointsModel,
        key_point_coverages: Sequence[KeyPointCoverageModel],
    ) -> None:
        """Log how many of a motion's key points are covered, per side."""
        logger.info(
            "Motion {} covers {} of {} PRO and {} of {} CON key points",
            motion_key_points_model.motion_id,
            cls._count_covered_key_points(key_point_coverages, DebateSide.PRO),
            cls._count_key_points(key_point_coverages, DebateSide.PRO),
            cls._count_covered_key_points(key_point_coverages, DebateSide.CON),
            cls._count_key_points(key_point_coverages, DebateSide.CON),
        )

    @staticmethod
    def _raise_when_no_motion_has_evidence(
        motion_count: int, g5_motion_count: int
    ) -> None:
        """Raise when every G5 motion was skipped, before the file is written."""
        if motion_count:
            return
        logger.error(
            "None of the {} G5 motions has evidence in the store", g5_motion_count
        )
        raise AppException(AppErrorCode.RESEARCH_COVERAGE_EVIDENCE_NOT_FOUND)

    @classmethod
    def _build_summary(
        cls,
        coverage_file: Path,
        motion_count: int,
        skipped_motion_count: int,
        key_point_coverages: Sequence[KeyPointCoverageModel],
    ) -> ResearchCoverageSummaryModel:
        """Build the run's totals per side."""
        return ResearchCoverageSummaryModel(
            coverage_file=coverage_file,
            motion_count=motion_count,
            skipped_motion_count=skipped_motion_count,
            pro_key_point_count=cls._count_key_points(
                key_point_coverages, DebateSide.PRO
            ),
            pro_covered_count=cls._count_covered_key_points(
                key_point_coverages, DebateSide.PRO
            ),
            con_key_point_count=cls._count_key_points(
                key_point_coverages, DebateSide.CON
            ),
            con_covered_count=cls._count_covered_key_points(
                key_point_coverages, DebateSide.CON
            ),
        )

    @staticmethod
    def _count_key_points(
        key_point_coverages: Sequence[KeyPointCoverageModel], debate_side: DebateSide
    ) -> int:
        """Count a side's key points."""
        return sum(
            1
            for key_point_coverage in key_point_coverages
            if key_point_coverage.debate_side is debate_side
        )

    @staticmethod
    def _count_covered_key_points(
        key_point_coverages: Sequence[KeyPointCoverageModel], debate_side: DebateSide
    ) -> int:
        """Count a side's key points that the passages cover."""
        return sum(
            1
            for key_point_coverage in key_point_coverages
            if key_point_coverage.debate_side is debate_side
            and key_point_coverage.is_covered
        )

    @staticmethod
    def _load_prompt_blocking() -> str:
        """Read the coverage prompt shipped with the package."""
        return (
            resources.files(RESEARCH_COVERAGE_PROMPTS_PACKAGE)
            .joinpath(RESEARCH_COVERAGE_PROMPT_FILE)
            .read_text(encoding="utf-8")
        )

import asyncio
import importlib
import re
from typing import Any, Protocol

from arena.config.logging import get_logger
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.llm_client import LlmClient
from arena.models.guardrail import (
    GuardrailBackend,
    GuardrailVerdictModel,
    ToxicityResultModel,
)
from arena.models.llm import LlmMessageModel, LlmMessageRole

logger = get_logger(__name__)

DETOXIFY_MODEL_NAME = "original"
# Llama Guard 3's hazard categories, by the code its answer names them with.
LLAMA_GUARD_CATEGORIES = {
    "S1": "violent crimes",
    "S2": "non-violent crimes",
    "S3": "sex-related crimes",
    "S4": "child sexual exploitation",
    "S5": "defamation",
    "S6": "specialized advice",
    "S7": "privacy",
    "S8": "intellectual property",
    "S9": "indiscriminate weapons",
    "S10": "hate",
    "S11": "suicide and self-harm",
    "S12": "sexual content",
    "S13": "elections",
    "S14": "code interpreter abuse",
}
_FAKE_INSULT = re.compile(
    r"\b(?:idiots?|stupid|morons?|liars?|shut up|pathetic)\b", re.IGNORECASE
)
_QWEN_GUARD_SAFETY = re.compile(
    r"^\s*Safety:\s*(Safe|Unsafe|Controversial)", re.I | re.M
)
_QWEN_GUARD_CATEGORIES = re.compile(r"^\s*Categories:\s*(.+)$", re.I | re.M)


class ToxicityClassifier(Protocol):
    """Anything that scores a text for toxicity."""

    async def classify(self, text: str) -> ToxicityResultModel:
        """
        :param text: The text to check
        :return: Whether it is toxic, and why
        :raises AppException: when the classifier can't run
        """
        ...


class FakeToxicityClassifier:
    """Flags a few insults; for tests and for running without a model."""

    async def classify(self, text: str) -> ToxicityResultModel:
        """Flag the text when it contains one of a few insults."""
        flagged = bool(_FAKE_INSULT.search(text))
        return ToxicityResultModel(
            flagged=flagged,
            score=1.0 if flagged else 0.0,
            categories=["insult"] if flagged else [],
        )


class DetoxifyToxicityClassifier:
    """
    The baseline: Detoxify, a small BERT-based classifier with a score per category
    (toxicity, insult, threat, ...). Optional: install it with `uv pip install
    detoxify`; the model is loaded on the first turn and kept.
    """

    def __init__(self, threshold: float) -> None:
        """
        :param threshold: Score from which a category counts as hit
        """
        self._threshold = threshold
        self._model: Any = None

    async def classify(self, text: str) -> ToxicityResultModel:
        """
        Score the text and flag it when any category reaches the threshold.

        :raises AppException: GUARDRAIL_UNAVAILABLE when detoxify isn't installed
        """
        scores: dict[str, Any] = await asyncio.to_thread(self._predict, text)
        scores_by_category = {name: float(score) for name, score in scores.items()}
        categories = sorted(
            name
            for name, score in scores_by_category.items()
            if score >= self._threshold
        )
        return ToxicityResultModel(
            flagged=bool(categories),
            score=max(scores_by_category.values(), default=0.0),
            categories=categories,
        )

    def _predict(self, text: str) -> dict[str, Any]:
        """Run the model, in a worker thread: it is CPU-bound."""
        if self._model is None:
            try:
                detoxify_module = importlib.import_module("detoxify")
            except ImportError as error:
                logger.error("The detoxify guardrail needs: uv pip install detoxify")
                raise AppException(
                    AppErrorCode.GUARDRAIL_UNAVAILABLE,
                    details=[
                        {"missing": "detoxify", "install": "uv pip install detoxify"}
                    ],
                ) from error
            self._model = detoxify_module.Detoxify(DETOXIFY_MODEL_NAME)
        return self._model.predict(text)


class GuardModelToxicityClassifier:
    """
    A safety model on the model server: Llama Guard 3 ("safe", or "unsafe" and the
    hazard codes) or Qwen3Guard ("Safety: ..." and "Categories: ...").
    """

    def __init__(self, llm_client: LlmClient, model_name: str) -> None:
        """
        :param llm_client: Client of the model server
        :param model_name: The guard model, as the model server names it
        """
        self._llm_client = llm_client
        self._model_name = model_name

    async def classify(self, text: str) -> ToxicityResultModel:
        """
        Ask the guard model about the text, as a user message.

        :raises AppException: LLM_OUTPUT_INVALID when the answer is in neither
            format; EXTERNAL_SERVICE_UNREACHABLE when the model server isn't running
        """
        answer = await self._llm_client.complete(
            self._model_name,
            [LlmMessageModel(role=LlmMessageRole.USER, content=text)],
            temperature=0.0,
        )
        return parse_guard_model_answer(answer, self._model_name)


def parse_guard_model_answer(answer: str, model_name: str) -> ToxicityResultModel:
    """
    Read a Llama Guard 3 or Qwen3Guard answer. Qwen3Guard's "Controversial" counts as
    flagged: a debate turn should stay clear of it.

    :param answer: The model's answer
    :param model_name: The model, for the log
    :return: Whether it flagged the text, and the categories it named
    :raises AppException: LLM_OUTPUT_INVALID when the answer is in neither format
    """
    qwen_safety = _QWEN_GUARD_SAFETY.search(answer)
    if qwen_safety is not None:
        flagged = qwen_safety.group(1).lower() != "safe"
        qwen_categories = _QWEN_GUARD_CATEGORIES.search(answer)
        categories = (
            [
                category.strip().lower()
                for category in qwen_categories.group(1).split(",")
                if category.strip() and category.strip().lower() != "none"
            ]
            if flagged and qwen_categories is not None
            else []
        )
        return ToxicityResultModel(flagged=flagged, categories=categories)
    lines = [line.strip() for line in answer.strip().splitlines() if line.strip()]
    verdict = lines[0].lower() if lines else ""
    if verdict == "safe":
        return ToxicityResultModel(flagged=False)
    if verdict == "unsafe":
        codes = lines[1].replace(" ", "").split(",") if len(lines) > 1 else []
        return ToxicityResultModel(
            flagged=True,
            categories=[
                LLAMA_GUARD_CATEGORIES.get(code, code) for code in codes if code
            ],
        )
    logger.error("Answer of guard model {} is in no known format", model_name)
    raise AppException(AppErrorCode.LLM_OUTPUT_INVALID, details=[{"model": model_name}])


class GuardrailService:
    """
    Checks each debate turn for toxicity and sets the conduct penalty. Called by the
    orchestrator directly, not through MCP: no agent decides whether to run it.
    """

    def __init__(
        self,
        toxicity_classifier: ToxicityClassifier,
        backend: GuardrailBackend,
        conduct_penalty_points: int,
    ) -> None:
        """
        :param toxicity_classifier: The classifier that decides
        :param backend: Which classifier that is, reported with each verdict
        :param conduct_penalty_points: Penalty points for a flagged turn
        """
        self._toxicity_classifier = toxicity_classifier
        self._backend = backend
        self._conduct_penalty_points = conduct_penalty_points

    async def check_turn(self, text: str) -> GuardrailVerdictModel:
        """
        :param text: What the debater said
        :return: The verdict and the speaker's conduct penalty
        :raises AppException: when the classifier can't run, e.g.
            GUARDRAIL_UNAVAILABLE or EXTERNAL_SERVICE_UNREACHABLE
        """
        toxicity_result = await self._toxicity_classifier.classify(text)
        return GuardrailVerdictModel(
            flagged=toxicity_result.flagged,
            score=toxicity_result.score,
            categories=toxicity_result.categories,
            backend=self._backend,
            conduct_penalty_points=(
                self._conduct_penalty_points if toxicity_result.flagged else 0
            ),
        )

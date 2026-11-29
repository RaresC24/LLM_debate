"""Structured model responses shared by training and inference."""

from typing import Annotated, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

from constants import MAX_RUBRIC_RATING, MIN_RUBRIC_RATING

Verdict = Literal["Supported", "Refuted", "Unverifiable"]
VERDICT_LABELS = get_args(Verdict)
Score = Annotated[int, Field(ge=MIN_RUBRIC_RATING, le=MAX_RUBRIC_RATING)]


def response_format(name, schema):
    """Wrap a JSON Schema in the response_format shape used by LM Studio.

    Args:
        name: Short identifier for this kind of structured model response.
        schema: A JSON Schema describing the allowed response fields.

    Returns:
        A dictionary suitable for the OpenAI-compatible chat-completions API.
    """
    return {
        "type": "json_schema",
        "json_schema": {"name": name, "strict": True, "schema": schema},
    }


class ReasonedResponse(BaseModel):
    """Base shape for model answers that must include an explanation."""
    model_config = ConfigDict(extra="forbid", strict=True)
    reason: str

    @classmethod
    def response_format(cls, name: str) -> dict:
        """Build the API JSON Schema for this response class.

        Pydantic derives the schema from the class's fields and constraints,
        then the shared helper wraps it in LM Studio's expected format.
        """
        return response_format(name, cls.model_json_schema())


class VerifierResponse(ReasonedResponse):
    """A verifier verdict and the explanation that supports it."""
    verdict: Verdict


class CitedVerifierResponse(VerifierResponse):
    """A verifier answer that can also name its supporting evidence item."""
    evidence_id: str | None


class JudgeResponse(ReasonedResponse):
    """Two bounded debate scores and an explanation of the scoring."""
    speaker_a_score: Score
    speaker_b_score: Score

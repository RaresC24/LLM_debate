"""Structured model responses shared by training and inference."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Verdict = Literal["Supported", "Refuted", "Unverifiable"]
Score = Annotated[int, Field(ge=1, le=5)]


class ReasonedResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    reason: str

    @classmethod
    def response_format(cls, name: str) -> dict:
        return {
            "type": "json_schema",
            "json_schema": {"name": name, "strict": True, "schema": cls.model_json_schema()},
        }


class VerifierResponse(ReasonedResponse):
    verdict: Verdict


class CitedVerifierResponse(VerifierResponse):
    evidence_id: str | None


class JudgeResponse(ReasonedResponse):
    speaker_a_score: Score
    speaker_b_score: Score

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class GuardrailBackend(StrEnum):
    """Which classifier scores the turns for toxicity."""

    FAKE = "fake"
    DETOXIFY = "detoxify"
    GUARD_MODEL = "guard_model"


class ToxicityResultModel(BaseModel):
    """What one classifier found in a text."""

    model_config = ConfigDict(frozen=True)

    flagged: bool = Field(description="True when the text crosses the line")
    score: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Highest category score; None for classifiers that only label",
    )
    categories: list[str] = Field(
        default_factory=list, description="Names of the categories that were hit"
    )


class GuardrailVerdictModel(BaseModel):
    """The guardrail's verdict on one debate turn, with its conduct penalty."""

    model_config = ConfigDict(frozen=True)

    flagged: bool = Field(description="True when the turn is toxic")
    score: float | None = Field(description="Highest category score, when known")
    categories: list[str] = Field(description="Categories that were hit")
    backend: GuardrailBackend = Field(description="Classifier that decided")
    conduct_penalty_points: int = Field(
        ge=0, description="Penalty points for the speaker; 0 when not flagged"
    )

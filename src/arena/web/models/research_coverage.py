from pathlib import Path
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from arena.models.motion import DebateSide


class KeyPointCoverageAnswerModel(BaseModel):
    """The model's answer on one key point: do the passages found cover it."""

    model_config = ConfigDict(frozen=True)

    is_covered: bool = Field(
        description="Whether at least one passage gives a fact, figure, study or "
        "example a debater could cite for the key point"
    )


class KeyPointCoverageModel(BaseModel):
    """
    Whether the evidence of a motion covers one of its key points: a line of the
    coverage file.
    """

    model_config = ConfigDict(frozen=True)

    motion_id: UUID = Field(description="Motion the key point belongs to")
    key_point_id: str = Field(min_length=1, description="The dataset's own id")
    key_point_text: str = Field(min_length=1, description="The key point")
    debate_side: DebateSide = Field(description="The side it argues")
    is_covered: bool = Field(description="Whether the passages found cover it")
    source_urls: list[str] = Field(
        description="URLs of the passages the model read, best first; empty when "
        "the search found none"
    )


class ResearchCoverageSummaryModel(BaseModel):
    """What a coverage run measured over golden set G5, in totals per side."""

    model_config = ConfigDict(frozen=True)

    coverage_file: Path = Field(description="JSON-lines file of every key point")
    motion_count: int = Field(ge=0, description="G5 motions measured")
    skipped_motion_count: int = Field(
        ge=0, description="G5 motions skipped because the store has no evidence"
    )
    pro_key_point_count: int = Field(ge=0, description="PRO key points measured")
    pro_covered_count: int = Field(ge=0, description="PRO key points covered")
    con_key_point_count: int = Field(ge=0, description="CON key points measured")
    con_covered_count: int = Field(ge=0, description="CON key points covered")

    @property
    def covered_share(self) -> float:
        """Share of the key points measured that the evidence covers, from 0 to 1."""
        key_point_count = self.pro_key_point_count + self.con_key_point_count
        if not key_point_count:
            return 0.0
        return (self.pro_covered_count + self.con_covered_count) / key_point_count

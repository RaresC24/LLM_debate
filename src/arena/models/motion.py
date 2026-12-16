from enum import StrEnum
from pathlib import Path
from typing import Self
from uuid import UUID, uuid5

from pydantic import BaseModel, ConfigDict, Field

# Fixed, so a motion gets the same id in every run, on every machine.
MOTION_ID_NAMESPACE = UUID("2d1f6a5e-8c43-4b7e-9a0f-3e5b7c9d1a24")


class DebateSide(StrEnum):
    """The side a debater argues, or the side a piece of evidence supports."""

    PRO = "pro"
    CON = "con"


class MotionModel(BaseModel):
    """The contested statement that is debated."""

    model_config = ConfigDict(frozen=True)

    motion_id: UUID = Field(
        description="Stable id: the same motion text always gets the same id"
    )
    motion_text: str = Field(
        min_length=1, description="The statement, with its whitespace collapsed"
    )

    @classmethod
    def build_from_motion_text(cls, motion_text: str) -> Self:
        """
        Build a motion with its stable id, a uuid5 of its text.

        Whitespace is collapsed first, so a motion copied with other line breaks
        keeps its id.

        :param motion_text: The statement
        :return: The motion
        """
        collapsed_text = " ".join(motion_text.split())
        return cls(
            motion_id=uuid5(MOTION_ID_NAMESPACE, collapsed_text),
            motion_text=collapsed_text,
        )


class MotionDataset(StrEnum):
    """Public dataset a motion was taken from."""

    ARGKP = "argkp"
    CLAIM_STANCE = "claim_stance"


class MotionSplit(StrEnum):
    """
    Which experiments may use a motion: dev for tuning prompts and settings, test
    for the reported results.
    """

    DEV = "dev"
    TEST = "test"


class DatasetMotionModel(MotionModel):
    """A motion of the benchmark set, a line of `data/motions.jsonl`."""

    motion_dataset: MotionDataset = Field(description="Dataset it was taken from")
    motion_split: MotionSplit = Field(description="Split it belongs to")


class KeyPointModel(BaseModel):
    """
    A key point: one of the main arguments on a side of a motion, written by an
    expert.
    """

    model_config = ConfigDict(frozen=True)

    key_point_id: str = Field(min_length=1, description="The dataset's own id")
    key_point_text: str = Field(min_length=1, description="The key point")
    debate_side: DebateSide = Field(description="The side it argues")


class MotionKeyPointsModel(BaseModel):
    """
    A motion with the key points research should find evidence for: a line of
    golden set G5, `data/golden/g5_coverage.jsonl`.
    """

    model_config = ConfigDict(frozen=True)

    motion_id: UUID = Field(description="Id of the motion, as in `data/motions.jsonl`")
    motion_text: str = Field(min_length=1, description="The motion")
    key_points: list[KeyPointModel] = Field(
        min_length=1, description="Its key points, both sides, in the dataset's order"
    )


class MotionLoadSummaryModel(BaseModel):
    """What loading the motion datasets wrote."""

    model_config = ConfigDict(frozen=True)

    motion_file: Path = Field(description="JSON-lines file the motions went to")
    key_point_file: Path = Field(description="JSON-lines file golden set G5 went to")
    argkp_motion_count: int = Field(ge=0, description="Motions taken from ArgKP")
    claim_stance_motion_count: int = Field(
        ge=0, description="Motions taken from Claim Stance, ArgKP's left out"
    )
    dev_motion_count: int = Field(ge=0, description="Motions in the dev split")
    key_point_count: int = Field(ge=0, description="Key points in golden set G5")

from enum import StrEnum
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

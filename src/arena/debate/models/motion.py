from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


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

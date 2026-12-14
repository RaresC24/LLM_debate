import pytest
from pydantic import ValidationError

from arena.models.motion import (
    DebateSide,
    KeyPointModel,
    MotionKeyPointsModel,
    MotionModel,
)


class TestMotionModel:
    def test_build_from_motion_text_gives_one_motion_one_stable_id(self) -> None:
        motion_model = MotionModel.build_from_motion_text(
            "  This house would ban\n nuclear power "
        )

        assert motion_model.motion_text == "This house would ban nuclear power"
        assert motion_model == MotionModel.build_from_motion_text(
            "This house would ban nuclear power"
        )
        assert str(motion_model.motion_id) == "88c2a482-6ac8-51cc-b150-34caee401ab6"

    def test_build_from_motion_text_gives_other_motions_other_ids(self) -> None:
        assert (
            MotionModel.build_from_motion_text("Ban nuclear power").motion_id
            != MotionModel.build_from_motion_text("Ban coal power").motion_id
        )


class TestMotionKeyPointsModel:
    def test_refuses_a_motion_without_key_points(self) -> None:
        motion_model = MotionModel.build_from_motion_text("Ban nuclear power")

        with pytest.raises(ValidationError):
            MotionKeyPointsModel(
                motion_id=motion_model.motion_id,
                motion_text=motion_model.motion_text,
                key_points=[],
            )

    def test_reads_back_its_own_json_line(self) -> None:
        motion_model = MotionModel.build_from_motion_text("Ban nuclear power")
        motion_key_points = MotionKeyPointsModel(
            motion_id=motion_model.motion_id,
            motion_text=motion_model.motion_text,
            key_points=[
                KeyPointModel(
                    key_point_id="kp_1_0",
                    key_point_text="Reactors are safe",
                    debate_side=DebateSide.CON,
                )
            ],
        )

        assert (
            MotionKeyPointsModel.model_validate_json(
                motion_key_points.model_dump_json()
            )
            == motion_key_points
        )

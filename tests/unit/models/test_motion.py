from arena.models.motion import MotionModel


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

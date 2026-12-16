from pathlib import Path

import pytest

from arena.debate.helper.motion_dataset_reader import MotionDatasetReader
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.models.motion import DebateSide, KeyPointModel, MotionModel

ARGKP_HEADER = "key_point_id,key_point,topic,stance\n"
HOMESCHOOLING_TOPIC = "Homeschooling should be banned"
CHILD_ACTORS_TOPIC = "We should ban the use of child actors"
CLAIM_STANCE_HEADER = "topicId,split,topicText,claims.claimId,claims.stance\n"
GOOD_KEY_POINT_ROW = "kp_0_0,Point,Ban boxing,1\n"


def write_text_file(text_file: Path, text: str) -> Path:
    text_file.parent.mkdir(parents=True, exist_ok=True)
    text_file.write_text(text, encoding="utf-8")
    return text_file


class TestMotionDatasetReader:
    @pytest.fixture
    def argkp_directory(self, tmp_path: Path) -> Path:
        argkp_directory = tmp_path / "argkp"
        write_text_file(
            argkp_directory / "kpm_data" / "key_points_train.csv",
            ARGKP_HEADER
            + "kp_0_0,Mainstream schools build social  skills,"
            + f"{HOMESCHOOLING_TOPIC},1\n"
            + f'kp_0_1,"Parents know their child, best",{HOMESCHOOLING_TOPIC},-1\n',
        )
        write_text_file(
            argkp_directory / "test_data" / "key_points_test.csv",
            ARGKP_HEADER + f"kp_1_0,Child actors miss school,{CHILD_ACTORS_TOPIC},1\n",
        )
        return argkp_directory

    @pytest.mark.asyncio
    async def test_list_argkp_motion_key_points_groups_key_points_by_topic(
        self, argkp_directory: Path
    ) -> None:
        motion_key_points = await MotionDatasetReader().list_argkp_motion_key_points(
            argkp_directory
        )

        assert [
            (motion_key_points_model.motion_text, motion_key_points_model.motion_id)
            for motion_key_points_model in motion_key_points
        ] == [
            (topic, MotionModel.build_from_motion_text(topic).motion_id)
            for topic in (HOMESCHOOLING_TOPIC, CHILD_ACTORS_TOPIC)
        ]
        assert motion_key_points[0].key_points == [
            KeyPointModel(
                key_point_id="kp_0_0",
                key_point_text="Mainstream schools build social skills",
                debate_side=DebateSide.PRO,
            ),
            KeyPointModel(
                key_point_id="kp_0_1",
                key_point_text="Parents know their child, best",
                debate_side=DebateSide.CON,
            ),
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("folder_name", ["argkp", "missing"])
    async def test_list_argkp_motion_key_points_raises_without_key_point_files(
        self, tmp_path: Path, folder_name: str
    ) -> None:
        write_text_file(tmp_path / "argkp" / "arguments_train.csv", "arg_id,argument\n")
        argkp_directory = tmp_path / folder_name

        with pytest.raises(AppException) as error:
            await MotionDatasetReader().list_argkp_motion_key_points(argkp_directory)

        assert error.value.error_code is AppErrorCode.MOTION_DATASET_INVALID
        assert error.value.details == [{"path": str(argkp_directory)}]

    @pytest.mark.asyncio
    async def test_list_argkp_motion_key_points_names_the_missing_columns(
        self, tmp_path: Path
    ) -> None:
        key_point_file = write_text_file(
            tmp_path / "key_points_dev.csv",
            "kp_id,key_point,topic\nkp_0_0,Point,Topic\n",
        )

        with pytest.raises(AppException) as error:
            await MotionDatasetReader().list_argkp_motion_key_points(tmp_path)

        assert error.value.error_code is AppErrorCode.MOTION_DATASET_INVALID
        assert error.value.details == [
            {
                "path": str(key_point_file),
                "missing_columns": ["key_point_id", "stance"],
            }
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "key_point_rows",
        [
            GOOD_KEY_POINT_ROW + "kp_0_1,Point,Ban boxing,0\n",
            GOOD_KEY_POINT_ROW + "kp_0_1,Point,Ban boxing,+1\n",
            GOOD_KEY_POINT_ROW + "kp_0_1,  ,Ban boxing,1\n",
            GOOD_KEY_POINT_ROW + "kp_0_1,Point,,1\n",
            GOOD_KEY_POINT_ROW + "kp_0_1,Point\n",
        ],
    )
    async def test_list_argkp_motion_key_points_names_the_line_of_a_bad_row(
        self, tmp_path: Path, key_point_rows: str
    ) -> None:
        key_point_file = write_text_file(
            tmp_path / "key_points_dev.csv", ARGKP_HEADER + key_point_rows
        )

        with pytest.raises(AppException) as error:
            await MotionDatasetReader().list_argkp_motion_key_points(tmp_path)

        assert error.value.error_code is AppErrorCode.MOTION_DATASET_INVALID
        assert error.value.details == [{"path": str(key_point_file), "line_number": 3}]

    @pytest.mark.asyncio
    async def test_list_argkp_motion_key_points_raises_on_a_file_that_isnt_utf8(
        self, tmp_path: Path
    ) -> None:
        key_point_file = tmp_path / "key_points_dev.csv"
        key_point_file.write_bytes(ARGKP_HEADER.encode() + b"kp_0_0,\xff,Topic,1\n")

        with pytest.raises(AppException) as error:
            await MotionDatasetReader().list_argkp_motion_key_points(tmp_path)

        assert error.value.error_code is AppErrorCode.MOTION_DATASET_INVALID
        assert error.value.details == [{"path": str(key_point_file)}]

    @pytest.mark.asyncio
    async def test_list_claim_stance_motions_reads_each_topic_once(
        self, tmp_path: Path
    ) -> None:
        train_file = tmp_path / "train.csv"
        train_file.write_bytes(
            (
                "\ufeff"
                + CLAIM_STANCE_HEADER
                + "1,train,This house supports  nuclear power,1,PRO\n"
                + "1,train,This house supports nuclear power,2,CON\n"
            ).encode()
        )
        test_file = write_text_file(
            tmp_path / "test.csv",
            CLAIM_STANCE_HEADER
            + '2,test,"This house would ban boxing, now",3,PRO\n'
            + "1,test,This house supports nuclear power,4,PRO\n",
        )

        motion_models = await MotionDatasetReader().list_claim_stance_motions(
            [train_file, test_file]
        )

        assert motion_models == [
            MotionModel.build_from_motion_text("This house supports nuclear power"),
            MotionModel.build_from_motion_text("This house would ban boxing, now"),
        ]

    @pytest.mark.asyncio
    async def test_list_claim_stance_motions_raises_on_a_missing_file(
        self, tmp_path: Path
    ) -> None:
        claim_stance_file = tmp_path / "train.csv"

        with pytest.raises(AppException) as error:
            await MotionDatasetReader().list_claim_stance_motions([claim_stance_file])

        assert error.value.error_code is AppErrorCode.MOTION_DATASET_INVALID
        assert error.value.details == [{"path": str(claim_stance_file)}]

    @pytest.mark.asyncio
    async def test_list_claim_stance_motions_raises_without_the_topic_column(
        self, tmp_path: Path
    ) -> None:
        claim_stance_file = write_text_file(
            tmp_path / "train.csv", "topicId,topic\n1,Ban boxing\n"
        )

        with pytest.raises(AppException) as error:
            await MotionDatasetReader().list_claim_stance_motions([claim_stance_file])

        assert error.value.details == [
            {"path": str(claim_stance_file), "missing_columns": ["topicText"]}
        ]

    @pytest.mark.asyncio
    async def test_list_claim_stance_motions_names_the_line_of_a_row_without_topic(
        self, tmp_path: Path
    ) -> None:
        claim_stance_file = write_text_file(
            tmp_path / "train.csv",
            CLAIM_STANCE_HEADER + "1,train,Ban boxing,1,PRO\n2,test, ,2,CON\n",
        )

        with pytest.raises(AppException) as error:
            await MotionDatasetReader().list_claim_stance_motions([claim_stance_file])

        assert error.value.error_code is AppErrorCode.MOTION_DATASET_INVALID
        assert error.value.details == [
            {"path": str(claim_stance_file), "line_number": 3}
        ]

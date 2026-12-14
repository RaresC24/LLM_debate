from collections.abc import Sequence
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from arena.debate.helper.motion_dataset_reader import MotionDatasetReader
from arena.debate.models.motion import MotionLoadSummaryModel
from arena.debate.services.motion import MOTION_DEV_COUNT, MotionService
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.json_lines_file_helper import JsonLinesFileHelper
from arena.models.motion import (
    DatasetMotionModel,
    DebateSide,
    KeyPointModel,
    MotionDataset,
    MotionKeyPointsModel,
    MotionModel,
    MotionSplit,
)

ARGKP_DIRECTORY = Path("raw/argkp")
CLAIM_STANCE_FILES = [
    Path("raw/claim_stance/train.csv"),
    Path("raw/claim_stance/test.csv"),
]
MOTION_FILE = Path("out/motions.jsonl")
KEY_POINT_FILE = Path("out/g5_coverage.jsonl")
ARGKP_TOPICS = [f"We should ban practice {index}" for index in range(4)]
CLAIM_STANCE_TOPICS = [
    f"This house would subsidise sport {index}" for index in range(4)
]


def build_motion_key_points(motion_text: str) -> MotionKeyPointsModel:
    motion_model = MotionModel.build_from_motion_text(motion_text)
    return MotionKeyPointsModel(
        motion_id=motion_model.motion_id,
        motion_text=motion_model.motion_text,
        key_points=[
            KeyPointModel(
                key_point_id=f"kp_{side}",
                key_point_text=f"A {side} point",
                debate_side=side,
            )
            for side in DebateSide
        ],
    )


def set_dataset_topics(
    motion_dataset_reader_mock: AsyncMock,
    argkp_topics: Sequence[str],
    claim_stance_topics: Sequence[str],
) -> None:
    motion_dataset_reader_mock.list_argkp_motion_key_points.return_value = [
        build_motion_key_points(topic) for topic in argkp_topics
    ]
    motion_dataset_reader_mock.list_claim_stance_motions.return_value = [
        MotionModel.build_from_motion_text(topic) for topic in claim_stance_topics
    ]


async def load_dataset_motions(
    motion_service: MotionService, json_lines_file_helper_mock: AsyncMock
) -> list[DatasetMotionModel]:
    await motion_service.load_motions(
        ARGKP_DIRECTORY, CLAIM_STANCE_FILES, MOTION_FILE, KEY_POINT_FILE
    )
    return json_lines_file_helper_mock.write_json_lines.await_args_list[-2].args[1]


def list_dev_motion_texts(dataset_motions: Sequence[DatasetMotionModel]) -> set[str]:
    return {
        dataset_motion.motion_text
        for dataset_motion in dataset_motions
        if dataset_motion.motion_split is MotionSplit.DEV
    }


class TestMotionService:
    @pytest.fixture
    def motion_dataset_reader_mock(self) -> AsyncMock:
        motion_dataset_reader_mock = AsyncMock(spec=MotionDatasetReader)
        set_dataset_topics(
            motion_dataset_reader_mock, ARGKP_TOPICS, CLAIM_STANCE_TOPICS
        )
        return motion_dataset_reader_mock

    @pytest.fixture
    def json_lines_file_helper_mock(self) -> AsyncMock:
        return AsyncMock(spec=JsonLinesFileHelper)

    @pytest.fixture
    def motion_service(
        self,
        motion_dataset_reader_mock: AsyncMock,
        json_lines_file_helper_mock: AsyncMock,
    ) -> MotionService:
        return MotionService(motion_dataset_reader_mock, json_lines_file_helper_mock)

    @pytest.mark.asyncio
    async def test_load_motions_writes_the_motions_and_golden_set_g5(
        self,
        motion_service: MotionService,
        motion_dataset_reader_mock: AsyncMock,
        json_lines_file_helper_mock: AsyncMock,
    ) -> None:
        set_dataset_topics(
            motion_dataset_reader_mock,
            ARGKP_TOPICS,
            [*CLAIM_STANCE_TOPICS, ARGKP_TOPICS[0]],
        )

        load_summary = await motion_service.load_motions(
            ARGKP_DIRECTORY, CLAIM_STANCE_FILES, MOTION_FILE, KEY_POINT_FILE
        )

        motion_write, key_point_write = (
            json_lines_file_helper_mock.write_json_lines.await_args_list
        )
        assert motion_write.args[0] == MOTION_FILE
        assert [
            (dataset_motion.motion_text, dataset_motion.motion_dataset)
            for dataset_motion in motion_write.args[1]
        ] == [
            *((topic, MotionDataset.ARGKP) for topic in ARGKP_TOPICS),
            *((topic, MotionDataset.CLAIM_STANCE) for topic in CLAIM_STANCE_TOPICS),
        ]
        assert key_point_write.args == (
            KEY_POINT_FILE,
            [build_motion_key_points(topic) for topic in ARGKP_TOPICS],
        )
        motion_dataset_reader_mock.list_argkp_motion_key_points.assert_awaited_once_with(
            ARGKP_DIRECTORY
        )
        motion_dataset_reader_mock.list_claim_stance_motions.assert_awaited_once_with(
            CLAIM_STANCE_FILES
        )
        assert load_summary == MotionLoadSummaryModel(
            motion_file=MOTION_FILE,
            key_point_file=KEY_POINT_FILE,
            argkp_motion_count=4,
            claim_stance_motion_count=4,
            dev_motion_count=MOTION_DEV_COUNT,
            key_point_count=8,
        )

    @pytest.mark.asyncio
    async def test_load_motions_gives_the_same_split_whatever_the_file_order(
        self,
        motion_service: MotionService,
        motion_dataset_reader_mock: AsyncMock,
        json_lines_file_helper_mock: AsyncMock,
    ) -> None:
        dataset_motions = await load_dataset_motions(
            motion_service, json_lines_file_helper_mock
        )
        set_dataset_topics(
            motion_dataset_reader_mock, ARGKP_TOPICS[::-1], CLAIM_STANCE_TOPICS[::-1]
        )
        reordered_motions = await load_dataset_motions(
            motion_service, json_lines_file_helper_mock
        )

        assert len(list_dev_motion_texts(dataset_motions)) == MOTION_DEV_COUNT
        assert list_dev_motion_texts(dataset_motions) == list_dev_motion_texts(
            reordered_motions
        )

    @pytest.mark.asyncio
    async def test_load_motions_puts_every_motion_in_dev_when_there_are_few(
        self,
        motion_service: MotionService,
        motion_dataset_reader_mock: AsyncMock,
        json_lines_file_helper_mock: AsyncMock,
    ) -> None:
        set_dataset_topics(motion_dataset_reader_mock, ARGKP_TOPICS[:1], [])

        dataset_motions = await load_dataset_motions(
            motion_service, json_lines_file_helper_mock
        )

        assert [dataset_motion.motion_split for dataset_motion in dataset_motions] == [
            MotionSplit.DEV
        ]

    @pytest.mark.asyncio
    async def test_load_motions_writes_nothing_when_a_dataset_is_invalid(
        self,
        motion_service: MotionService,
        motion_dataset_reader_mock: AsyncMock,
        json_lines_file_helper_mock: AsyncMock,
    ) -> None:
        motion_dataset_reader_mock.list_claim_stance_motions.side_effect = AppException(
            AppErrorCode.MOTION_DATASET_INVALID
        )

        with pytest.raises(AppException) as error:
            await motion_service.load_motions(
                ARGKP_DIRECTORY, CLAIM_STANCE_FILES, MOTION_FILE, KEY_POINT_FILE
            )

        assert error.value.error_code is AppErrorCode.MOTION_DATASET_INVALID
        json_lines_file_helper_mock.write_json_lines.assert_not_awaited()

import asyncio
import csv
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from arena.config.logging import get_logger
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.models.motion import (
    DebateSide,
    KeyPointModel,
    MotionKeyPointsModel,
    MotionModel,
)

logger = get_logger(__name__)

# The KPA 2021 shared task's files: key_points_train.csv, key_points_dev.csv and
# key_points_test.csv, one row per key point with the topic it belongs to.
ARGKP_KEY_POINT_FILE_PATTERN = "key_points_*.csv"
ARGKP_KEY_POINT_ID_COLUMN = "key_point_id"
ARGKP_KEY_POINT_COLUMN = "key_point"
ARGKP_TOPIC_COLUMN = "topic"
ARGKP_STANCE_COLUMN = "stance"
ARGKP_COLUMNS = (
    ARGKP_KEY_POINT_ID_COLUMN,
    ARGKP_KEY_POINT_COLUMN,
    ARGKP_TOPIC_COLUMN,
    ARGKP_STANCE_COLUMN,
)
ARGKP_STANCE_SIDES = {"1": DebateSide.PRO, "-1": DebateSide.CON}
# Claim Stance has one row per claim, the topic repeated on each.
CLAIM_STANCE_TOPIC_COLUMN = "topicText"
MOTION_DATASET_ENCODING = "utf-8-sig"


class MotionDatasetReader:
    """
    Reads motions and key points from the IBM Debater datasets you download:
    ArgKP-2021 (topics with expert key points) and Claim Stance (topics with
    claims).

    Every column it reads is checked in each file's header, so a different release
    fails with the missing columns named. Reading CSV files is file work, so it
    runs in a worker thread. Holds no state.
    """

    async def list_argkp_motion_key_points(
        self, argkp_directory: Path
    ) -> list[MotionKeyPointsModel]:
        """
        Read every ArgKP topic as a motion with its key points.

        Every `key_points_*.csv` under the folder is read, in name order, and a
        topic's key points keep the files' order.

        :param argkp_directory: Folder holding the key-point files, in any subfolder
        :return: The motions, in the order their topics first appear
        :raises AppException: MOTION_DATASET_INVALID when there is no key-point
            file, a file can't be read or lacks a column, or a row has an empty
            value or a stance other than 1 or -1
        """
        return await asyncio.to_thread(
            self._list_argkp_motion_key_points_blocking, argkp_directory
        )

    async def list_claim_stance_motions(
        self, claim_stance_files: Sequence[Path]
    ) -> list[MotionModel]:
        """
        Read every Claim Stance topic as a motion.

        :param claim_stance_files: The dataset's CSV files, one per split
        :return: The motions, once each, in the order their topics first appear
        :raises AppException: MOTION_DATASET_INVALID when a file can't be read,
            lacks the topic column or has a row without a topic
        """
        return await asyncio.to_thread(
            self._list_claim_stance_motions_blocking, claim_stance_files
        )

    @classmethod
    def _list_argkp_motion_key_points_blocking(
        cls, argkp_directory: Path
    ) -> list[MotionKeyPointsModel]:
        """Read and group the key-point files, blocking the calling thread."""
        key_point_files = sorted(argkp_directory.rglob(ARGKP_KEY_POINT_FILE_PATTERN))
        if not key_point_files:
            logger.error(
                "No {} under {}", ARGKP_KEY_POINT_FILE_PATTERN, argkp_directory
            )
            raise cls._build_invalid_dataset_exception(argkp_directory)
        key_points_by_motion_text: dict[str, list[KeyPointModel]] = {}
        for key_point_file in key_point_files:
            for line_number, csv_row in cls._list_csv_rows(
                key_point_file, ARGKP_COLUMNS
            ):
                motion_text = cls._find_value(
                    key_point_file, line_number, csv_row, ARGKP_TOPIC_COLUMN
                )
                key_points_by_motion_text.setdefault(motion_text, []).append(
                    cls._build_key_point(key_point_file, line_number, csv_row)
                )
        return [
            cls._build_motion_key_points(motion_text, key_points)
            for motion_text, key_points in key_points_by_motion_text.items()
        ]

    @classmethod
    def _list_claim_stance_motions_blocking(
        cls, claim_stance_files: Sequence[Path]
    ) -> list[MotionModel]:
        """Read the topics of every file's claim rows, blocking the calling thread."""
        motion_models: dict[str, MotionModel] = {}
        for claim_stance_file in claim_stance_files:
            for line_number, csv_row in cls._list_csv_rows(
                claim_stance_file, (CLAIM_STANCE_TOPIC_COLUMN,)
            ):
                motion_model = MotionModel.build_from_motion_text(
                    cls._find_value(
                        claim_stance_file,
                        line_number,
                        csv_row,
                        CLAIM_STANCE_TOPIC_COLUMN,
                    )
                )
                motion_models.setdefault(motion_model.motion_text, motion_model)
        return list(motion_models.values())

    @staticmethod
    def _build_motion_key_points(
        motion_text: str, key_points: list[KeyPointModel]
    ) -> MotionKeyPointsModel:
        """Build a topic's motion, with its stable id, and its key points."""
        motion_model = MotionModel.build_from_motion_text(motion_text)
        return MotionKeyPointsModel(
            motion_id=motion_model.motion_id,
            motion_text=motion_model.motion_text,
            key_points=key_points,
        )

    @classmethod
    def _build_key_point(
        cls, key_point_file: Path, line_number: int, csv_row: Mapping[str, str]
    ) -> KeyPointModel:
        """
        Build the key point of one row.

        :raises AppException: MOTION_DATASET_INVALID when a value is empty or the
            stance is neither 1 nor -1
        """
        stance = cls._find_value(
            key_point_file, line_number, csv_row, ARGKP_STANCE_COLUMN
        )
        debate_side = ARGKP_STANCE_SIDES.get(stance)
        if debate_side is None:
            logger.error("{} line {}: unknown stance", key_point_file, line_number)
            raise cls._build_invalid_dataset_exception(key_point_file, line_number)
        return KeyPointModel(
            key_point_id=cls._find_value(
                key_point_file, line_number, csv_row, ARGKP_KEY_POINT_ID_COLUMN
            ),
            key_point_text=cls._find_value(
                key_point_file, line_number, csv_row, ARGKP_KEY_POINT_COLUMN
            ),
            debate_side=debate_side,
        )

    @classmethod
    def _list_csv_rows(
        cls, csv_file: Path, required_columns: Collection[str]
    ) -> list[tuple[int, dict[str, str]]]:
        """
        Read a CSV file's rows, each with the line it ends on.

        :raises AppException: MOTION_DATASET_INVALID when the file can't be read or
            its header lacks a required column
        """
        try:
            with csv_file.open(
                encoding=MOTION_DATASET_ENCODING, newline=""
            ) as csv_stream:
                csv_reader = csv.DictReader(csv_stream)
                missing_columns = [
                    column
                    for column in required_columns
                    if column not in (csv_reader.fieldnames or [])
                ]
                if missing_columns:
                    logger.error("{} lacks the columns {}", csv_file, missing_columns)
                    raise cls._build_invalid_dataset_exception(
                        csv_file, missing_columns=missing_columns
                    )
                return [(csv_reader.line_num, csv_row) for csv_row in csv_reader]
        except (OSError, UnicodeDecodeError, csv.Error) as error:
            logger.exception("Reading the motion dataset {} failed", csv_file)
            raise cls._build_invalid_dataset_exception(csv_file) from error

    @classmethod
    def _find_value(
        cls, csv_file: Path, line_number: int, csv_row: Mapping[str, Any], column: str
    ) -> str:
        """
        Return a row's value with its whitespace collapsed.

        :raises AppException: MOTION_DATASET_INVALID when it is empty
        """
        value = csv_row.get(column)
        text = " ".join(value.split()) if isinstance(value, str) else ""
        if not text:
            logger.error("{} line {}: no {}", csv_file, line_number, column)
            raise cls._build_invalid_dataset_exception(csv_file, line_number)
        return text

    @staticmethod
    def _build_invalid_dataset_exception(
        dataset_path: Path,
        line_number: int | None = None,
        missing_columns: list[str] | None = None,
    ) -> AppException:
        """Build the error of a dataset file, with the line or columns at fault."""
        details: dict[str, Any] = {"path": str(dataset_path)}
        if line_number is not None:
            details["line_number"] = line_number
        if missing_columns is not None:
            details["missing_columns"] = missing_columns
        return AppException(AppErrorCode.MOTION_DATASET_INVALID, details=[details])

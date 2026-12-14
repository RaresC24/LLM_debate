import random
from collections.abc import Collection, Sequence
from pathlib import Path
from uuid import UUID

from arena.config.logging import get_logger
from arena.debate.helper.motion_dataset_reader import MotionDatasetReader
from arena.debate.models.motion import MotionLoadSummaryModel
from arena.helper.json_lines_file_helper import JsonLinesFileHelper
from arena.models.motion import (
    DatasetMotionModel,
    MotionDataset,
    MotionKeyPointsModel,
    MotionModel,
    MotionSplit,
)

logger = get_logger(__name__)

MOTION_DEV_COUNT = 5
# Fixed, so every run puts the same motions in the dev split.
MOTION_SPLIT_SEED = 20241205


class MotionService:
    """
    Builds the benchmark's motion list and golden set G5 from the IBM Debater
    datasets. Stateless.
    """

    def __init__(
        self,
        motion_dataset_reader: MotionDatasetReader,
        json_lines_file_helper: JsonLinesFileHelper,
    ) -> None:
        """
        :param motion_dataset_reader: Reads the downloaded datasets
        :param json_lines_file_helper: Writes the motion list and golden set G5
        """
        self._motion_dataset_reader = motion_dataset_reader
        self._json_lines_file_helper = json_lines_file_helper

    async def load_motions(
        self,
        argkp_directory: Path,
        claim_stance_files: Sequence[Path],
        motion_file: Path,
        key_point_file: Path,
    ) -> MotionLoadSummaryModel:
        """
        Write every motion of both datasets with its split, and each ArgKP motion's
        key points as golden set G5.

        A Claim Stance topic with the same text as an ArgKP one is kept once, as
        ArgKP's. MOTION_DEV_COUNT motions, drawn with a fixed seed from the motions
        sorted by id, form the dev split and the rest the test split, so the same
        files always give the same split. Both files are read in full before either
        is written, and each replaces its older version.

        :param argkp_directory: Folder holding ArgKP-2021's key-point files
        :param claim_stance_files: Claim Stance's CSV files, one per split
        :param motion_file: JSON-lines file for the motions
        :param key_point_file: JSON-lines file for golden set G5
        :return: How many motions and key points were written
        :raises AppException: MOTION_DATASET_INVALID when a dataset file is
            missing, can't be read or has the wrong shape; DATA_FILE_WRITE_FAILED
            when an output file can't be written
        """
        argkp_motion_key_points = (
            await self._motion_dataset_reader.list_argkp_motion_key_points(
                argkp_directory
            )
        )
        claim_stance_motions = (
            await self._motion_dataset_reader.list_claim_stance_motions(
                claim_stance_files
            )
        )
        dataset_motions = self._build_dataset_motions(
            argkp_motion_key_points, claim_stance_motions
        )
        await self._json_lines_file_helper.write_json_lines(
            motion_file, dataset_motions
        )
        await self._json_lines_file_helper.write_json_lines(
            key_point_file, argkp_motion_key_points
        )
        return self._build_summary(
            motion_file, key_point_file, dataset_motions, argkp_motion_key_points
        )

    @classmethod
    def _build_dataset_motions(
        cls,
        argkp_motion_key_points: Sequence[MotionKeyPointsModel],
        claim_stance_motions: Sequence[MotionModel],
    ) -> list[DatasetMotionModel]:
        """List ArgKP's motions, then Claim Stance's new ones, each with its split."""
        motion_dataset_by_motion: dict[MotionModel, MotionDataset] = {
            MotionModel(
                motion_id=motion_key_points.motion_id,
                motion_text=motion_key_points.motion_text,
            ): MotionDataset.ARGKP
            for motion_key_points in argkp_motion_key_points
        }
        for motion_model in claim_stance_motions:
            motion_dataset_by_motion.setdefault(
                motion_model, MotionDataset.CLAIM_STANCE
            )
        dev_motion_ids = cls._find_dev_motion_ids(
            [motion_model.motion_id for motion_model in motion_dataset_by_motion]
        )
        return [
            DatasetMotionModel(
                motion_id=motion_model.motion_id,
                motion_text=motion_model.motion_text,
                motion_dataset=motion_dataset,
                motion_split=MotionSplit.DEV
                if motion_model.motion_id in dev_motion_ids
                else MotionSplit.TEST,
            )
            for motion_model, motion_dataset in motion_dataset_by_motion.items()
        ]

    @staticmethod
    def _find_dev_motion_ids(motion_ids: Collection[UUID]) -> set[UUID]:
        """Draw the dev split's motions with the fixed seed, from the sorted ids."""
        return set(
            random.Random(MOTION_SPLIT_SEED).sample(
                sorted(motion_ids), min(MOTION_DEV_COUNT, len(motion_ids))
            )
        )

    @staticmethod
    def _build_summary(
        motion_file: Path,
        key_point_file: Path,
        dataset_motions: Sequence[DatasetMotionModel],
        argkp_motion_key_points: Sequence[MotionKeyPointsModel],
    ) -> MotionLoadSummaryModel:
        """Count what was written."""
        return MotionLoadSummaryModel(
            motion_file=motion_file,
            key_point_file=key_point_file,
            argkp_motion_count=len(argkp_motion_key_points),
            claim_stance_motion_count=sum(
                dataset_motion.motion_dataset is MotionDataset.CLAIM_STANCE
                for dataset_motion in dataset_motions
            ),
            dev_motion_count=sum(
                dataset_motion.motion_split is MotionSplit.DEV
                for dataset_motion in dataset_motions
            ),
            key_point_count=sum(
                len(motion_key_points.key_points)
                for motion_key_points in argkp_motion_key_points
            ),
        )

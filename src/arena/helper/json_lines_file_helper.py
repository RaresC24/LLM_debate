import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from arena.config.logging import get_logger
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException

logger = get_logger(__name__)

JSON_LINES_TEMPORARY_SUFFIX = ".tmp"

JsonLinesModelT = TypeVar("JsonLinesModelT", bound=BaseModel)


class JsonLinesFileHelper:
    """
    Reads and writes the app's data files: one JSON object per line, each a model.
    Holds no state.
    """

    async def read_json_lines(
        self, file_path: Path, model_type: type[JsonLinesModelT]
    ) -> list[JsonLinesModelT]:
        """
        Read every line of a data file as a model; blank lines are skipped.

        :param file_path: File to read
        :param model_type: Model each line must match
        :return: The models, in file order
        :raises AppException: DATA_FILE_UNREADABLE when the file can't be read or a
            line doesn't match the model
        """
        return await asyncio.to_thread(
            self._read_json_lines_blocking, file_path, model_type
        )

    async def write_json_lines(
        self, file_path: Path, models: Sequence[BaseModel]
    ) -> None:
        """
        Write the models, one JSON object per line, replacing an older file.

        The lines go to a temporary file next to it, renamed when complete, so a
        crash never leaves half a file for the next stage to read.

        :param file_path: File to write; missing folders are created
        :param models: The models, in the order to write them
        :raises AppException: DATA_FILE_WRITE_FAILED when the file can't be written
        """
        await asyncio.to_thread(self._write_json_lines_blocking, file_path, models)

    @staticmethod
    def _read_json_lines_blocking(
        file_path: Path, model_type: type[JsonLinesModelT]
    ) -> list[JsonLinesModelT]:
        """Read and validate the file line by line, blocking the thread."""
        models: list[JsonLinesModelT] = []
        line_number = 0
        try:
            with file_path.open(encoding="utf-8") as file_stream:
                for line in file_stream:
                    line_number += 1
                    if line.strip():
                        models.append(model_type.model_validate_json(line))
        except (OSError, UnicodeDecodeError, ValidationError) as error:
            logger.exception(
                "Reading line {} of the data file {} failed", line_number, file_path
            )
            raise AppException(
                AppErrorCode.DATA_FILE_UNREADABLE,
                details=[{"path": str(file_path), "line_number": line_number}],
            ) from error
        return models

    @staticmethod
    def _write_json_lines_blocking(
        file_path: Path, models: Sequence[BaseModel]
    ) -> None:
        """Write the file under a temporary name and rename it, blocking the thread."""
        temporary_file = file_path.with_name(
            file_path.name + JSON_LINES_TEMPORARY_SUFFIX
        )
        try:
            file_path.parent.mkdir(parents=True, exist_ok=True)
            with temporary_file.open(
                "w", encoding="utf-8", newline="\n"
            ) as temporary_file_stream:
                for model in models:
                    temporary_file_stream.write(model.model_dump_json() + "\n")
            temporary_file.replace(file_path)
        except OSError as error:
            logger.exception("Writing the data file {} failed", file_path)
            raise AppException(
                AppErrorCode.DATA_FILE_WRITE_FAILED, details=[{"path": str(file_path)}]
            ) from error

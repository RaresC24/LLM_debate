import asyncio
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from arena.config.logging import get_logger
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException

logger = get_logger(__name__)

JSON_LINES_TEMPORARY_SUFFIX = ".tmp"


class JsonLinesFileHelper:
    """
    Writes the app's data files: one JSON object per line, each a model. Holds no
    state.
    """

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

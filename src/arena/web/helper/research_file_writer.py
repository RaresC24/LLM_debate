import asyncio
from collections.abc import Sequence
from pathlib import Path

from arena.config.logging import get_logger
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.web.models.research import ResearchEvidenceModel

logger = get_logger(__name__)

RESEARCH_TEMPORARY_SUFFIX = ".tmp"


class ResearchFileWriter:
    """Writes a research run's evidence as a JSON-lines file; holds no state."""

    async def write_research_evidence(
        self, research_file: Path, research_evidence: Sequence[ResearchEvidenceModel]
    ) -> None:
        """
        Write the evidence, one JSON object per line, replacing an older file.

        The lines go to a temporary file next to it, renamed when complete, so a
        crash never leaves half a file for the evidence store to ingest.

        :param research_file: File to write; missing folders are created
        :param research_evidence: The evidence, in the order to write it
        :raises AppException: RESEARCH_FILE_WRITE_FAILED when the file can't be
            written
        """
        await asyncio.to_thread(
            self._write_research_evidence_blocking, research_file, research_evidence
        )

    @staticmethod
    def _write_research_evidence_blocking(
        research_file: Path, research_evidence: Sequence[ResearchEvidenceModel]
    ) -> None:
        """Write the file under a temporary name and rename it, blocking the thread."""
        temporary_file = research_file.with_name(
            research_file.name + RESEARCH_TEMPORARY_SUFFIX
        )
        try:
            research_file.parent.mkdir(parents=True, exist_ok=True)
            with temporary_file.open(
                "w", encoding="utf-8", newline="\n"
            ) as temporary_file_stream:
                for research_evidence_model in research_evidence:
                    temporary_file_stream.write(
                        research_evidence_model.model_dump_json() + "\n"
                    )
            temporary_file.replace(research_file)
        except OSError as error:
            logger.exception("Writing the research file {} failed", research_file)
            raise AppException(
                AppErrorCode.RESEARCH_FILE_WRITE_FAILED,
                details=[{"path": str(research_file)}],
            ) from error

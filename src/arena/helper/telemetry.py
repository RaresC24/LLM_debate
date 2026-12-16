import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

from arena.config.logging import get_logger
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.request_context import RequestContext
from arena.models.telemetry import SpanKind, SpanModel, SpanStatus

logger = get_logger(__name__)


@dataclass
class OpenSpan:
    """What the code being measured can add to its span before it ends."""

    role: str | None = None
    debate_id: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0


class TraceRecorder:
    """
    Writes one JSONL line per tool call, resource read and model call: name,
    duration, status, role, debate and tokens. Created once per process; the file is
    only created when the first span ends. With no path, it records nothing.
    """

    def __init__(self, trace_path: Path | None) -> None:
        """
        :param trace_path: File the spans are appended to; None turns recording off
        """
        self._trace_path = trace_path
        self._trace_file: TextIO | None = None

    @property
    def trace_path(self) -> Path | None:
        """The trace file; None when recording is off."""
        return self._trace_path

    @contextmanager
    def span(
        self,
        kind: SpanKind,
        name: str,
        role: str | None = None,
        debate_id: str | None = None,
    ) -> Iterator[OpenSpan]:
        """
        Measure the block: its duration, and whether it raised. The exception goes on
        unchanged; a failure to write the span is logged, never raised.

        :param kind: What is measured
        :param name: Tool, resource or model name
        :param role: Caller's role, when known already
        :param debate_id: Debate, when known
        :return: The open span, for the role and token counts
        """
        open_span = OpenSpan(role=role, debate_id=debate_id)
        started_at = datetime.now(UTC)
        start = time.perf_counter()
        status, error_code = SpanStatus.OK, None
        try:
            yield open_span
        except AppException as app_exception:
            status, error_code = SpanStatus.ERROR, app_exception.error_code.name
            raise
        except BaseException:
            status, error_code = SpanStatus.ERROR, AppErrorCode.INTERNAL_ERROR.name
            raise
        finally:
            self._write(
                SpanModel(
                    kind=kind,
                    name=name,
                    started_at=started_at,
                    duration_ms=round((time.perf_counter() - start) * 1000, 3),
                    status=status,
                    error_code=error_code,
                    trace_id=RequestContext.get_trace_id(),
                    role=open_span.role,
                    debate_id=open_span.debate_id,
                    prompt_tokens=open_span.prompt_tokens,
                    completion_tokens=open_span.completion_tokens,
                )
            )

    def close(self) -> None:
        """Close the trace file, if one was opened."""
        if self._trace_file is not None:
            self._trace_file.close()
            self._trace_file = None

    def _write(self, span_model: SpanModel) -> None:
        if self._trace_path is None:
            return
        try:
            if self._trace_file is None:
                self._trace_path.parent.mkdir(parents=True, exist_ok=True)
                self._trace_file = self._trace_path.open("a", encoding="utf-8")
            self._trace_file.write(span_model.model_dump_json() + "\n")
            self._trace_file.flush()
        except OSError:
            logger.exception("Writing a span to {} failed", self._trace_path)

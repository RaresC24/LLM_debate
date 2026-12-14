from pathlib import Path

import pytest

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.request_context import RequestContext
from arena.helper.telemetry import TraceRecorder
from arena.models.telemetry import SpanKind, SpanModel, SpanStatus


def read_spans(trace_path: Path) -> list[SpanModel]:
    return [
        SpanModel.model_validate_json(line)
        for line in trace_path.read_text().splitlines()
    ]


class TestTraceRecorder:
    def test_writes_one_line_per_span_with_what_the_block_added(
        self, tmp_path: Path
    ) -> None:
        trace_path = tmp_path / "traces" / "trace.jsonl"
        trace_recorder = TraceRecorder(trace_path)
        token = RequestContext.set_trace_id("trace-1")

        with trace_recorder.span(SpanKind.TOOL, "web_search", debate_id="d1") as span:
            span.role = "verifier"
        RequestContext.reset_trace_id(token)
        trace_recorder.close()

        (span_model,) = read_spans(trace_path)
        assert (span_model.kind, span_model.name, span_model.status) == (
            SpanKind.TOOL,
            "web_search",
            SpanStatus.OK,
        )
        assert (span_model.role, span_model.debate_id, span_model.trace_id) == (
            "verifier",
            "d1",
            "trace-1",
        )
        assert span_model.duration_ms >= 0

    @pytest.mark.parametrize(
        ("error", "error_code"),
        [
            (AppException(AppErrorCode.PAGE_NOT_FOUND), "PAGE_NOT_FOUND"),
            (RuntimeError("boom"), "INTERNAL_ERROR"),
        ],
    )
    def test_records_a_failed_block_and_lets_the_error_through(
        self, tmp_path: Path, error: Exception, error_code: str
    ) -> None:
        trace_path = tmp_path / "trace.jsonl"
        trace_recorder = TraceRecorder(trace_path)

        with pytest.raises(type(error)), trace_recorder.span(SpanKind.TOOL, "x"):
            raise error
        trace_recorder.close()

        (span_model,) = read_spans(trace_path)
        assert (span_model.status, span_model.error_code) == (
            SpanStatus.ERROR,
            error_code,
        )

    def test_creates_no_file_until_a_span_ends(self, tmp_path: Path) -> None:
        trace_path = tmp_path / "trace.jsonl"

        TraceRecorder(trace_path).close()

        assert not trace_path.exists()

    def test_records_nothing_without_a_path(self) -> None:
        trace_recorder = TraceRecorder(None)

        with trace_recorder.span(SpanKind.LLM, "qwen3:8b"):
            pass

        assert trace_recorder.trace_path is None

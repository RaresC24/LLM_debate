from datetime import UTC, datetime
from pathlib import Path

from arena.models.telemetry import SpanKind, SpanModel, SpanStatus
from arena.services.telemetry_report import (
    build_report,
    list_trace_files,
    percentile,
    read_spans,
    render_markdown,
)

STARTED_AT = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)


def build_span(
    name: str,
    duration_ms: float = 10.0,
    kind: SpanKind = SpanKind.TOOL,
    status: SpanStatus = SpanStatus.OK,
    role: str | None = "verifier",
    debate_id: str | None = "d1",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
) -> SpanModel:
    return SpanModel(
        kind=kind,
        name=name,
        started_at=STARTED_AT,
        duration_ms=duration_ms,
        status=status,
        role=role,
        debate_id=debate_id,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )


class TestPercentile:
    def test_uses_the_nearest_rank(self) -> None:
        values = [float(value) for value in range(1, 21)]

        assert percentile(values, 0.5) == 10.0
        assert percentile(values, 0.95) == 19.0
        assert percentile([7.0], 0.95) == 7.0


class TestBuildReport:
    def test_sums_each_name_and_estimates_the_cost(self) -> None:
        spans = [
            build_span("retrieve_evidence", 10.0),
            build_span("retrieve_evidence", 30.0, status=SpanStatus.ERROR),
            build_span(
                "qwen3:8b",
                900.0,
                kind=SpanKind.LLM,
                role=None,
                debate_id=None,
                prompt_tokens=1500,
                completion_tokens=500,
            ),
        ]

        report = build_report(spans, skipped_lines=1, cost_per_1k_tokens=0.5)

        assert (report.span_count, report.error_count, report.skipped_lines) == (
            3,
            1,
            1,
        )
        assert report.estimated_cost == 1.0
        rows = {row.name: row for row in report.rows}
        assert (rows["retrieve_evidence"].calls, rows["retrieve_evidence"].errors) == (
            2,
            1,
        )
        assert rows["retrieve_evidence"].mean_ms == 20.0
        assert rows["qwen3:8b"].prompt_tokens == 1500

    def test_counts_the_verifier_search_calls_per_recorded_claim(self) -> None:
        spans = [
            build_span("ledger_lookup"),
            build_span("retrieve_evidence"),
            build_span("web_search"),
            build_span("fetch_page"),
            build_span("ledger_add"),
            build_span("retrieve_evidence"),
            build_span("ledger_add"),
            build_span("ledger_add", status=SpanStatus.ERROR),
            build_span("check_health"),
            build_span("get_ledger", role="judge"),
            build_span("retrieve_evidence", debate_id="d2"),
        ]

        report = build_report(spans, skipped_lines=0, cost_per_1k_tokens=0.0)

        debates = {debate.debate_id: debate for debate in report.debates}
        assert (debates["d1"].verifier_tool_calls, debates["d1"].claims_recorded) == (
            5,
            2,
        )
        assert debates["d1"].tool_calls_per_claim == 2.5
        assert debates["d2"].tool_calls_per_claim is None


class TestReadingTraces:
    def test_reads_the_jsonl_files_of_a_folder_and_skips_bad_lines(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "a.jsonl").write_text(
            build_span("web_search").model_dump_json() + "\nnot json\n\n"
        )
        (tmp_path / "notes.txt").write_text("ignored")

        spans, skipped_lines = read_spans(list_trace_files([tmp_path]))

        assert [span.name for span in spans] == ["web_search"]
        assert skipped_lines == 1

    def test_ignores_a_path_that_does_not_exist(self, tmp_path: Path) -> None:
        assert list_trace_files([tmp_path / "missing"]) == []


class TestRenderMarkdown:
    def test_writes_a_row_per_name_and_a_row_per_debate(self) -> None:
        report = build_report(
            [build_span("retrieve_evidence", 12.0), build_span("ledger_add")],
            skipped_lines=0,
            cost_per_1k_tokens=0.0,
        )

        markdown = render_markdown(report)

        assert "| tool | retrieve_evidence | 1 | 0 | 12.0 | 12.0 | 12.0 | 0 | 0 |" in (
            markdown
        )
        assert "| d1 | 1 | 1 | 1.00 |" in markdown

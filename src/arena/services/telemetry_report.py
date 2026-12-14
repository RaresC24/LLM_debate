import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

from pydantic import ValidationError

from arena.models.telemetry import (
    DebateTelemetryModel,
    SpanKind,
    SpanModel,
    SpanStatus,
    TelemetryReportModel,
    TelemetryRowModel,
)

TRACE_FILE_PATTERN = "*.jsonl"
# The verifier's bookkeeping, not its search for evidence: left out of tool calls
# per claim.
NOT_SEARCH_TOOLS = frozenset({"ledger_add", "ledger_update", "check_health"})
CLAIM_RECORDING_TOOL = "ledger_add"
VERIFIER_ROLE = "verifier"


def list_trace_files(paths: Sequence[Path]) -> list[Path]:
    """
    :param paths: Trace files, or folders whose *.jsonl files are read
    :return: The files, sorted, each once
    """
    trace_files: set[Path] = set()
    for path in paths:
        if path.is_dir():
            trace_files.update(path.glob(TRACE_FILE_PATTERN))
        elif path.exists():
            trace_files.add(path)
    return sorted(trace_files)


def read_spans(trace_files: Iterable[Path]) -> tuple[list[SpanModel], int]:
    """
    :param trace_files: JSONL trace files
    :return: The spans, and how many lines weren't valid spans
    """
    spans: list[SpanModel] = []
    skipped_lines = 0
    for trace_file in trace_files:
        for line in trace_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                spans.append(SpanModel.model_validate_json(line))
            except ValidationError:
                skipped_lines += 1
    return spans, skipped_lines


def percentile(sorted_values: Sequence[float], share: float) -> float:
    """
    Nearest-rank percentile: the smallest value with at least `share` of the values
    at or below it.

    :param sorted_values: Values sorted from low to high; not empty
    :param share: E.g. 0.95 for the 95th percentile
    :return: The percentile
    """
    rank = max(math.ceil(share * len(sorted_values)), 1)
    return sorted_values[rank - 1]


def build_report(
    spans: Sequence[SpanModel], skipped_lines: int, cost_per_1k_tokens: float
) -> TelemetryReportModel:
    """
    Sum the spans per tool, resource and model, and per debate.

    :param spans: The spans read
    :param skipped_lines: Lines that weren't valid spans
    :param cost_per_1k_tokens: Price of 1,000 tokens
    :return: The report
    """
    spans_by_name: dict[tuple[SpanKind, str], list[SpanModel]] = defaultdict(list)
    for span in spans:
        spans_by_name[(span.kind, span.name)].append(span)
    rows = []
    for (kind, name), named_spans in sorted(spans_by_name.items()):
        durations = sorted(span.duration_ms for span in named_spans)
        rows.append(
            TelemetryRowModel(
                kind=kind,
                name=name,
                calls=len(named_spans),
                errors=sum(span.status is SpanStatus.ERROR for span in named_spans),
                mean_ms=round(sum(durations) / len(durations), 3),
                p50_ms=percentile(durations, 0.5),
                p95_ms=percentile(durations, 0.95),
                prompt_tokens=sum(span.prompt_tokens for span in named_spans),
                completion_tokens=sum(span.completion_tokens for span in named_spans),
            )
        )
    prompt_tokens = sum(span.prompt_tokens for span in spans)
    completion_tokens = sum(span.completion_tokens for span in spans)
    return TelemetryReportModel(
        span_count=len(spans),
        skipped_lines=skipped_lines,
        error_count=sum(span.status is SpanStatus.ERROR for span in spans),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        estimated_cost=round(
            (prompt_tokens + completion_tokens) / 1000 * cost_per_1k_tokens, 6
        ),
        rows=rows,
        debates=_build_debate_rows(spans),
    )


def _build_debate_rows(spans: Sequence[SpanModel]) -> list[DebateTelemetryModel]:
    """Tool calls per recorded claim, for each debate the verifier worked on."""
    tool_calls: dict[str, int] = defaultdict(int)
    claims_recorded: dict[str, int] = defaultdict(int)
    for span in spans:
        if (
            span.kind is not SpanKind.TOOL
            or span.role != VERIFIER_ROLE
            or span.debate_id is None
        ):
            continue
        if span.name == CLAIM_RECORDING_TOOL and span.status is SpanStatus.OK:
            claims_recorded[span.debate_id] += 1
        elif span.name not in NOT_SEARCH_TOOLS:
            tool_calls[span.debate_id] += 1
    return [
        DebateTelemetryModel(
            debate_id=debate_id,
            verifier_tool_calls=tool_calls[debate_id],
            claims_recorded=claims_recorded[debate_id],
            tool_calls_per_claim=(
                round(tool_calls[debate_id] / claims_recorded[debate_id], 2)
                if claims_recorded[debate_id]
                else None
            ),
        )
        for debate_id in sorted(set(tool_calls) | set(claims_recorded))
    ]


def render_markdown(report: TelemetryReportModel) -> str:
    """
    Write the report as markdown tables, readable in a terminal or a pull request.

    :param report: The report
    :return: The markdown
    """
    lines = [
        "# Telemetry",
        "",
        f"{report.span_count} spans, {report.error_count} errors, "
        f"{report.prompt_tokens} prompt tokens + {report.completion_tokens} "
        f"completion tokens, estimated cost {report.estimated_cost:.4f}"
        + (f"; {report.skipped_lines} lines skipped" if report.skipped_lines else ""),
        "",
        "| Kind | Name | Calls | Errors | Mean ms | p50 ms | p95 ms | Tokens in | "
        "Tokens out |",
        "|---|---|--:|--:|--:|--:|--:|--:|--:|",
    ]
    lines += [
        f"| {row.kind.value} | {row.name} | {row.calls} | {row.errors} | "
        f"{row.mean_ms:.1f} | {row.p50_ms:.1f} | {row.p95_ms:.1f} | "
        f"{row.prompt_tokens} | {row.completion_tokens} |"
        for row in report.rows
    ]
    if report.debates:
        lines += [
            "",
            "## Verifier per debate",
            "",
            "| Debate | Tool calls | Claims recorded | Tool calls per claim |",
            "|---|--:|--:|--:|",
        ]
        lines += [
            f"| {debate.debate_id} | {debate.verifier_tool_calls} | "
            f"{debate.claims_recorded} | "
            + (
                f"{debate.tool_calls_per_claim:.2f}"
                if debate.tool_calls_per_claim is not None
                else "-"
            )
            + " |"
            for debate in report.debates
        ]
    return "\n".join(lines) + "\n"

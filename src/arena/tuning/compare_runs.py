"""Produce a quality and throughput comparison from saved LM Studio runs."""

import argparse
import json
import math
from pathlib import Path

from arena.tuning.constants import VERIFIER_PREDICTIONS_FILE, VERIFIER_REPORT_FILE

from .data_util.jsonl import read_jsonl
from .data_util.models import DatasetRecord, NonEmptyText
from .data_util.responses import Verdict
from .sft_runtime import write_json

QUALITY_METRICS = ("macro_f1", "refuted_precision", "invalid_response_rate")
PERFORMANCE_METRICS = (
    "workers",
    "elapsed_seconds",
    "requests_per_second",
    "median_request_latency_ms",
)


class Prediction(DatasetRecord):
    id: NonEmptyText
    expected_verdict: Verdict
    predicted_verdict: Verdict | None
    raw_response: str | None
    latency_ms: float | None
    error: str | None
    error_detail: str | None = None


def load_run(directory):
    """Load a run's report and the exact claim IDs and expected labels it used."""
    report = json.loads((directory / VERIFIER_REPORT_FILE).read_text(encoding="utf-8"))
    predictions = list(read_jsonl(directory / VERIFIER_PREDICTIONS_FILE, Prediction))
    ids = {row.id: row.expected_verdict for row in predictions}
    if (
        not isinstance(report, dict)
        or report.get("backend") != "lm_studio"
        or not predictions
        or len(ids) != len(predictions)
    ):
        raise ValueError(
            f"Expected an LM Studio report with unique prediction IDs in {directory}"
        )
    counts = report.get("counts")
    if not isinstance(counts, dict) or counts.get("selected") != len(predictions):
        raise ValueError(
            f"Prediction row count does not match the saved report in {directory}"
        )
    if not isinstance(report.get("model"), str) or not report["model"].strip():
        raise ValueError(f"Model ID is missing in {directory}")
    return report, ids


def comparison_rows(names, before, after, *, comparable):
    """Retain raw measurements and calculate deltas only when comparable."""
    entries = {}
    for name in names:
        first, second = before.get(name), after.get(name)
        for value in (first, second):
            if value is not None and (
                type(value) not in (int, float) or not math.isfinite(value)
            ):
                raise ValueError(f"Invalid numeric measurement for {name}")
        delta = (
            second - first
            if comparable and first is not None and second is not None
            else None
        )
        entries[name] = {"baseline": first, "candidate": second, "delta": delta}
    return entries


def compare_runs(baseline, candidate):
    first, first_ids = load_run(baseline)
    second, second_ids = load_run(candidate)
    issues = []
    for field in ("system_prompt", "generation"):
        if not first.get(field) or first[field] != second.get(field):
            issues.append(f"{field} differs or is missing")
    first_digest = (first.get("dataset") or {}).get("sha256")
    second_digest = (second.get("dataset") or {}).get("sha256")
    if not first_digest or first_digest != second_digest:
        issues.append("Dataset SHA-256 differs or is missing")
    if first_ids != second_ids:
        issues.append("Selected claim IDs or expected verdicts differ")
    for label, report in (("Baseline", first), ("Candidate", second)):
        if (
            report.get("complete") is not True
            or report["counts"].get("request_failures") != 0
        ):
            issues.append(f"{label} run is incomplete")

    first_metrics, second_metrics = (
        first.get("metrics") or {},
        second.get("metrics") or {},
    )
    quality_issues = list(issues)
    if any(
        first_metrics.get(name) is None or second_metrics.get(name) is None
        for name in QUALITY_METRICS
    ):
        quality_issues.append("One or more quality metrics are unavailable")
    performance_issues = list(issues)
    if first_ids == second_ids and list(first_ids) != list(second_ids):
        performance_issues.append(
            "Claim order differs, so timing may reflect a different request sequence"
        )
    if first["model"] != second["model"]:
        performance_issues.append(
            "Models differ, so performance changes cannot isolate worker count"
        )
    first_performance, second_performance = (
        first.get("performance") or {},
        second.get("performance") or {},
    )
    if not first_performance or not second_performance:
        performance_issues.append(
            "One or both runs lack batch performance measurements"
        )
    return {
        "analysis": "verifier_comparison",
        "baseline": {
            "path": str(baseline.resolve()),
            "model": first["model"],
            "counts": first["counts"],
        },
        "candidate": {
            "path": str(candidate.resolve()),
            "model": second["model"],
            "counts": second["counts"],
        },
        "dataset_sha256": first_digest if first_digest == second_digest else None,
        "quality_issues": quality_issues,
        "performance_issues": performance_issues,
        "quality": comparison_rows(
            QUALITY_METRICS,
            first_metrics,
            second_metrics,
            comparable=not quality_issues,
        ),
        "performance": comparison_rows(
            PERFORMANCE_METRICS,
            first_performance,
            second_performance,
            comparable=not performance_issues,
        ),
    }


def comparison_markdown(report):
    """Render the saved comparison, separating quality from throughput."""
    lines = ["# Verifier run comparison"]
    for label in ("baseline", "candidate"):
        run = report[label]
        counts = run["counts"]
        lines.append(
            f"- {label.title()} — `{run['model']}` ({counts['selected']} claims, "
            f"{counts.get('request_failures', 'unknown')} request failures)"
        )
    for section in ("quality", "performance"):
        lines.extend(["", f"## {section.title()}", ""])
        lines.extend(f"- {issue}" for issue in report[f"{section}_issues"])
        lines.extend(
            ["", "| Metric | Baseline | Candidate | Delta |", "|---|---:|---:|---:|"]
        )
        for name, row in report[section].items():
            values = [
                "—" if value is None else f"{value:.4g}" for value in row.values()
            ]
            lines.append(f"| {name} | {' | '.join(values)} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument(
        "--output", required=True, type=Path, help="New output directory"
    )
    args = parser.parse_args()
    try:
        report = compare_runs(args.baseline, args.candidate)
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "comparison.json", report)
        (args.output / "comparison.md").write_text(
            comparison_markdown(report), encoding="utf-8"
        )
        print(f"Wrote comparison to {args.output}")
    except (OSError, TypeError, AttributeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

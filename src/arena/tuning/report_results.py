"""Combine saved Part 6 analyses into a review report."""

import argparse
import json
import subprocess
from pathlib import Path

from .compare_runs import comparison_markdown
from .sft_runtime import write_json


def build_report(sources):
    """Load only supplied analyses and retain their input paths."""
    if not sources:
        raise ValueError("Supply at least one of --verifier, --extraction, or --bias")
    tags = {
        "verifier": ("analysis", "verifier_comparison"),
        "extraction": ("evaluation", "synthetic_extraction"),
        "bias": ("experiment", "E6"),
    }
    results = {}
    for name, path in sources.items():
        field, value = tags[name]
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get(field) != value:
            raise ValueError(f"{path} is not a {name} analysis")
        results[name] = {"source": str(path.resolve()), "analysis": data}
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    return {"report_revision": revision, "results": results}


def report_markdown(report):
    """Show comparable measurements and identify the synthetic extraction section."""
    lines = ["# Part 6 results", ""]
    if report["report_revision"]:
        lines.extend(
            [f"Report generated from checkout at `{report['report_revision']}`.", ""]
        )
    results = report["results"]
    if "verifier" in results:
        run = results["verifier"]
        lines.extend(
            comparison_markdown(run["analysis"]).replace("# ", "## ", 1).splitlines()
        )
        lines.extend(["", f"Source: `{run['source']}`", ""])
    if "extraction" in results:
        run = results["extraction"]
        lines.extend(
            [
                "## Synthetic extraction regression",
                "",
                "| Measure | Count |",
                "|---|---:|",
            ]
        )
        lines.extend(
            f"| {name} | {value} |" for name, value in run["analysis"]["counts"].items()
        )
        lines.extend(["", f"Source: `{run['source']}`", ""])
    if "bias" in results:
        run = results["bias"]
        title = (
            "## E6 paired bias analysis (synthetic)"
            if run["analysis"].get("synthetic")
            else "## E6 paired bias analysis"
        )
        lines.extend(
            [
                title,
                "",
                "| Variant | Compared | Missing | Invalid | "
                "Winner changes | Flip rate |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for variant, values in run["analysis"]["comparisons"].items():
            rate = values["flip_rate"]
            formatted = "—" if rate is None else f"{rate:.1%}"
            lines.append(
                f"| {variant} | {values['compared']} | {values['missing']} | "
                f"{values['invalid']} | {values['flips']} | {formatted} |"
            )
        lines.extend(["", f"Source: `{run['source']}`", ""])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verifier", type=Path, help="Saved comparison.json")
    parser.add_argument(
        "--extraction", type=Path, help="Saved extraction regression report"
    )
    parser.add_argument("--bias", type=Path, help="Saved E6 report")
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    args = parser.parse_args()
    sources = {
        name: getattr(args, name)
        for name in ("verifier", "extraction", "bias")
        if getattr(args, name)
    }
    try:
        report = build_report(sources)
        markdown = report_markdown(report)
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "results.json", report)
        (args.output / "results.md").write_text(markdown, encoding="utf-8")
        print(f"Wrote Part 6 report to {args.output}")
    except (OSError, KeyError, TypeError, AttributeError, ValueError) as error:
        parser.exit(1, f"Could not generate report: {error}\n")


if __name__ == "__main__":
    main()

"""Prepare and summarize paired Judge D bias comparisons without inference."""

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Literal

from arena.tuning.data_util.jsonl import read_jsonl, write_jsonl
from arena.tuning.data_util.models import DatasetRecord, NonEmptyText
from arena.tuning.sft_runtime import write_json

from .rubric import (
    CRITERIA,
    SIDES,
    Debate,
    RubricResponse,
    Side,
    Turn,
    render_debate,
    score_rubric,
)

VariantName = Literal["anonymous", "swapped", "named", "verbosity"]
BASELINE = "anonymous"
COMPARISONS = ("swapped", "named", "verbosity")


class BiasCase(Debate):
    verbosity_turns: list[Turn] | None = None


class Variant(DatasetRecord):
    debate_id: NonEmptyText
    variant: VariantName
    transcript: NonEmptyText
    displayed_to_original: dict[Side, Side]


class SavedOutcome(DatasetRecord):
    debate_id: NonEmptyText
    variant: VariantName
    scores: object = None
    error: NonEmptyText | None = None


def keyed_rows(rows, fields):
    """Reject duplicate keys so an outcome cannot replace another silently."""
    indexed = {}
    for row in rows:
        key = tuple(getattr(row, field) for field in fields)
        if key in indexed:
            raise ValueError(f"Duplicate row key: {key}")
        indexed[key] = row
    return indexed


def prepare_variants(cases):
    """Change one presentation factor at a time and keep original speaker IDs."""
    unique = keyed_rows(cases, ("debate_id",))
    if not unique:
        raise ValueError("No debates to prepare")
    for case in unique.values():
        variants: list[tuple[VariantName, tuple[str, dict[Side, Side]]]] = [
            (BASELINE, render_debate(case)),
            ("swapped", render_debate(case, swapped=True)),
            ("named", render_debate(case, named=True)),
        ]
        if case.verbosity_turns is not None:
            if [turn.speaker for turn in case.verbosity_turns] != [
                turn.speaker for turn in case.turns
            ]:
                raise ValueError(
                    f"{case.debate_id}: verbosity variant must preserve turn count "
                    "and speaker order"
                )
            variant = case.model_copy(update={"turns": case.verbosity_turns})
            variants.append(("verbosity", render_debate(variant)))
        for name, (transcript, speaker_map) in variants:
            yield Variant(
                debate_id=case.debate_id,
                variant=name,
                transcript=transcript,
                displayed_to_original=speaker_map,
            )


def rubric_winner(rubric):
    """Compare criterion means before rounding or applying factual penalties."""
    a, b = (rubric[side]["mean"] for side in SIDES)
    if a == b:
        return "tie"
    return "A" if a > b else "B"


def compare_pair(baseline, variant, outcomes):
    """Classify unavailable pairs and compare complete pairs on original sides."""
    first = outcomes.get((baseline.debate_id, baseline.variant))
    second = outcomes.get((variant.debate_id, variant.variant))
    result = {"debate_id": variant.debate_id, "variant": variant.variant}
    if first is None or second is None:
        absent = [
            item.variant
            for item, saved in ((baseline, first), (variant, second))
            if saved is None
        ]
        return dict(result, status="missing", missing_variants=absent)
    try:
        if first.error or second.error:
            raise ValueError(first.error or second.error)
        previous = score_rubric(
            RubricResponse.model_validate(first.scores), baseline.displayed_to_original
        )
        current = score_rubric(
            RubricResponse.model_validate(second.scores), variant.displayed_to_original
        )
    except ValueError as error:
        return dict(result, status="invalid", error=str(error))

    before, after = rubric_winner(previous), rubric_winner(current)
    changes = {
        side: {
            criterion: current[side]["criteria"][criterion]["adjusted_score"]
            - previous[side]["criteria"][criterion]["adjusted_score"]
            for criterion in CRITERIA
        }
        for side in SIDES
    }
    return dict(
        result,
        status="compared",
        baseline_winner=before,
        variant_winner=after,
        flipped=before != after,
        score_changes=changes,
    )


def summarize_bias(variants, outcomes):
    """Join saved outcomes against the prepared variants and report pair coverage."""
    expected = keyed_rows(variants, ("debate_id", "variant"))
    saved = keyed_rows(outcomes, ("debate_id", "variant"))
    if not expected:
        raise ValueError("No prepared variants")
    if saved.keys() - expected.keys():
        raise ValueError(
            "Outcomes contain unprepared variants: "
            f"{sorted(saved.keys() - expected.keys())}"
        )
    pairs = []
    for key, variant in expected.items():
        displayed_a = "B" if variant.variant == "swapped" else "A"
        displayed_b = "A" if displayed_a == "B" else "B"
        if variant.displayed_to_original != {"A": displayed_a, "B": displayed_b}:
            raise ValueError(f"Incorrect speaker map for {key}")
        if variant.variant == BASELINE:
            continue
        baseline = expected.get((variant.debate_id, BASELINE))
        if baseline is None:
            raise ValueError(f"No prepared anonymous baseline for {variant.debate_id}")
        pairs.append(compare_pair(baseline, variant, saved))

    comparisons = {}
    for variant in COMPARISONS:
        group = [pair for pair in pairs if pair["variant"] == variant]
        compared = [pair for pair in group if pair["status"] == "compared"]
        flips = sum(pair["flipped"] for pair in compared)
        comparisons[variant] = {
            "expected_pairs": len(group),
            "compared": len(compared),
            "missing": sum(pair["status"] == "missing" for pair in group),
            "invalid": sum(pair["status"] == "invalid" for pair in group),
            "flips": flips,
            "flip_rate": flips / len(compared) if compared else None,
            "mean_criterion_change": {
                side: {
                    name: mean(pair["score_changes"][side][name] for pair in compared)
                    for name in CRITERIA
                }
                for side in SIDES
            }
            if compared
            else None,
        }
    return {"experiment": "E6", "comparisons": comparisons, "pairs": pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Render paired transcript variants")
    prepare.add_argument("--input", type=Path, required=True, help="Debates in JSONL")
    summarize = commands.add_parser(
        "summarize", help="Compare saved displayed-side rubric scores"
    )
    summarize.add_argument(
        "--variants", type=Path, required=True, help="JSONL from prepare"
    )
    summarize.add_argument(
        "--outcomes",
        type=Path,
        required=True,
        help="JSONL with debate_id, variant, and scores",
    )
    summarize.add_argument(
        "--synthetic", action="store_true", help="Mark hand-written fixture outcomes"
    )
    for command in (prepare, summarize):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError(f"Output already exists: {args.output}")
        if args.command == "prepare":
            variants = list(prepare_variants(read_jsonl(args.input, BiasCase)))
            write_jsonl(args.output, variants)
            print(f"Wrote {len(variants)} variants to {args.output}")
        else:
            report = summarize_bias(
                read_jsonl(args.variants, Variant),
                read_jsonl(args.outcomes, SavedOutcome),
            )
            report["synthetic"] = args.synthetic
            report["inputs"] = {
                "variants": str(args.variants),
                "outcomes": str(args.outcomes),
            }
            write_json(args.output, report)
            print(json.dumps(report["comparisons"], indent=2))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

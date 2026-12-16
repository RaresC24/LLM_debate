"""Compare saved claim extraction outputs with synthetic expected turns."""

import argparse
import json
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from .data_util.jsonl import read_jsonl
from .data_util.models import DatasetRecord, NonEmptyText
from .data_util.selection import normalized_claim
from .extract_claims import DebateTurn, ExtractedClaim
from .sft_runtime import write_json


class ExpectedTurn(DebateTurn):
    claims: list[NonEmptyText]


class SavedTurn(DatasetRecord):
    turn_id: NonEmptyText
    speaker: NonEmptyText
    claims: object = None
    raw_response: str | None = None
    error: NonEmptyText | None = None
    error_detail: str | None = None
    latency_ms: float | None = None


def index_turns(turns):
    indexed = {}
    for turn in turns:
        if turn.turn_id in indexed:
            raise ValueError(f"Duplicate turn_id: {turn.turn_id}")
        indexed[turn.turn_id] = turn
    return indexed


class TurnResult(TypedDict):
    turn_id: str
    speaker: str


class ComparedTurn(TurnResult):
    status: Literal["compared"]
    matched: int
    missing: list[str]
    unexpected: list[str]
    duplicates: list[str]
    quote_failures: list[str]


class SkippedTurn(TurnResult):
    status: Literal["missing_result", "invalid_response", "request_failure"]
    error: NotRequired[str]
    error_detail: NotRequired[str | None]


def compare_turn(
    expected: ExpectedTurn, saved: SavedTurn | None
) -> ComparedTurn | SkippedTurn:
    """Keep provenance failures, request failures, and content misses distinct."""
    row: TurnResult = {"turn_id": expected.turn_id, "speaker": expected.speaker}
    if saved is None:
        return {**row, "status": "missing_result"}
    if saved.error:
        status: Literal["invalid_response", "request_failure"] = (
            "invalid_response"
            if saved.error == "invalid_response"
            else "request_failure"
        )
        return {
            **row,
            "status": status,
            "error": saved.error,
            "error_detail": saved.error_detail,
        }
    if saved.speaker != expected.speaker or not isinstance(saved.claims, list):
        return {
            **row,
            "status": "invalid_response",
            "error": "Wrong speaker or missing claims list",
        }

    gold = {normalized_claim(claim): claim for claim in expected.claims}
    actual, duplicates, quote_failures = {}, [], []
    try:
        for item in saved.claims:
            if not isinstance(item, dict):
                raise ValueError("A claim must be an object")
            claim = ExtractedClaim.model_validate(
                {key: value for key, value in item.items() if key != "claim_id"}
            )
            if (
                not claim.source_quote.strip()
                or claim.source_quote not in expected.text
            ):
                quote_failures.append(claim.source_quote)
                continue
            key = normalized_claim(claim.claim)
            if key in actual:
                duplicates.append(claim.claim)
                continue
            actual[key] = claim.claim
    except ValueError as error:
        return {**row, "status": "invalid_response", "error": str(error)}

    return {
        **row,
        "status": "compared",
        "matched": len(gold.keys() & actual.keys()),
        "missing": [claim for key, claim in gold.items() if key not in actual],
        "unexpected": [claim for key, claim in actual.items() if key not in gold],
        "duplicates": duplicates,
        "quote_failures": quote_failures,
    }


def evaluate_extraction(expected_turns, saved_turns):
    """Report exact-match differences and coverage against synthetic expectations."""
    expected, saved = index_turns(expected_turns), index_turns(saved_turns)
    if not expected:
        raise ValueError("No expected turns to evaluate")
    rows = [
        compare_turn(turn, saved.get(turn_id)) for turn_id, turn in expected.items()
    ]
    compared = [row for row in rows if row["status"] == "compared"]
    extra_turns = sorted(saved.keys() - expected.keys())
    counts = {
        "expected_turns": len(expected),
        "compared_turns": len(compared),
        "missing_results": sum(row["status"] == "missing_result" for row in rows),
        "invalid_responses": sum(row["status"] == "invalid_response" for row in rows),
        "request_failures": sum(row["status"] == "request_failure" for row in rows),
        "matched_claims": sum(row["matched"] for row in compared),
        "missing_claims": sum(len(row["missing"]) for row in compared),
        "unexpected_claims": sum(len(row["unexpected"]) for row in compared),
        "duplicate_claims": sum(len(row["duplicates"]) for row in compared),
        "invalid_quotes": sum(len(row["quote_failures"]) for row in compared),
    }
    return {
        "evaluation": "synthetic_extraction",
        "counts": counts,
        "extra_turns": extra_turns,
        "turns": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expected",
        required=True,
        type=Path,
        help="Synthetic turns with expected claims in JSONL",
    )
    parser.add_argument(
        "--predictions",
        required=True,
        type=Path,
        help="Saved claims.jsonl from the extractor",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="New report JSON file"
    )
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError(f"Output already exists: {args.output}")
        report = evaluate_extraction(
            read_jsonl(args.expected, ExpectedTurn),
            read_jsonl(args.predictions, SavedTurn),
        )
        report["inputs"] = {
            "expected": str(args.expected),
            "predictions": str(args.predictions),
        }
        write_json(args.output, report)
        print(json.dumps(report["counts"], indent=2))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

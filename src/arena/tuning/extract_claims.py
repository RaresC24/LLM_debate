"""Extract checkable claims from a JSONL batch of debate turns."""

import argparse
import json
from collections import Counter
from functools import partial
from http.client import HTTPException
from pathlib import Path
from time import perf_counter

from pydantic import Field

from arena.exceptions.app_exception import AppException
from arena.tuning.constants import (
    CLAIM_EXTRACTION_MAX_TOKENS,
    CLAIM_EXTRACTION_PROMPT,
    CLAIM_EXTRACTION_REPORT_FILE,
    CLAIM_EXTRACTION_RESULTS_FILE,
    CLAIM_EXTRACTION_SCHEMA_NAME,
    QWEN_NO_THINK_SUFFIX,
)

from .data_util.jsonl import read_jsonl, write_jsonl
from .data_util.models import DatasetRecord, NonEmptyText
from .data_util.responses import response_format
from .data_util.selection import normalized_claim
from .sft_runtime import write_json
from .verifier_client import (
    add_worker_argument,
    batch_performance,
    default_base_url,
    describe_request_error,
    map_requests,
    request_answer,
    require_model,
)


class DebateTurn(DatasetRecord):
    """Keep the original turn text for verbatim quote validation."""

    turn_id: NonEmptyText
    speaker: NonEmptyText
    text: str


class ExtractedClaim(DatasetRecord):
    """A standalone assertion and the exact passage it came from."""

    claim: NonEmptyText
    source_quote: str = Field(min_length=1)


class ExtractionResponse(DatasetRecord):
    """The structured LM Studio reply, including turns with zero claims."""

    claims: list[ExtractedClaim]


def load_turns(path):
    """Validate all records before making requests so IDs map back to one turn."""
    turns = list(read_jsonl(path, DebateTurn))
    if not turns:
        raise ValueError(f"No debate turns in {path}")
    seen = set()
    for turn in turns:
        if not turn.text.strip():
            raise ValueError(f"Turn {turn.turn_id!r} has no text")
        if turn.turn_id in seen:
            raise ValueError(f"Duplicate turn_id: {turn.turn_id!r}")
        seen.add(turn.turn_id)
    return turns


def validate_claims(turn, answer):
    """Check all quotes, deduplicate equivalent wording, and assign claim IDs."""
    response = ExtractionResponse.model_validate_json(answer)
    claims = []
    seen = set()
    for item in response.claims:
        if not item.source_quote.strip() or item.source_quote not in turn.text:
            raise ValueError(f"Source quote is not verbatim: {item.source_quote!r}")
        key = normalized_claim(item.claim)
        if key in seen:
            continue
        seen.add(key)
        claims.append(
            {"claim_id": f"{turn.turn_id}:{len(claims) + 1}", **item.model_dump()}
        )
    return claims


def extract_turn(
    turn,
    model,
    base_url,
    schema,
    user_suffix,
    *,
    max_tokens=CLAIM_EXTRACTION_MAX_TOKENS,
):
    """Extract claims for one turn and keep API errors distinct from invalid replies."""
    messages = [
        {"role": "system", "content": CLAIM_EXTRACTION_PROMPT},
        {
            "role": "user",
            "content": json.dumps({"text": turn.text}, ensure_ascii=False)
            + user_suffix,
        },
    ]
    row = {
        "turn_id": turn.turn_id,
        "speaker": turn.speaker,
        "claims": None,
        "raw_response": None,
        "error": None,
    }
    start = perf_counter()
    try:
        answer = request_answer(
            model, base_url, messages, schema, max_tokens=max_tokens
        )
    except (AppException, OSError, HTTPException, ValueError) as error:
        row["error"], row["error_detail"] = describe_request_error(error)
    else:
        row["raw_response"] = answer
        try:
            row["claims"] = validate_claims(turn, answer)
        except ValueError as error:
            row["error"], row["error_detail"] = "invalid_response", str(error)
    row["latency_ms"] = (perf_counter() - start) * 1000
    return row


def run_extraction(args):
    """Process a fixture or debate batch and save ordered results and performance."""
    turns = load_turns(args.input)
    if args.output.exists():
        raise FileExistsError(f"Output directory already exists: {args.output}")
    require_model(args.model, args.base_url)
    schema = response_format(
        CLAIM_EXTRACTION_SCHEMA_NAME, ExtractionResponse.model_json_schema()
    )
    suffix = QWEN_NO_THINK_SUFFIX if args.no_think else ""
    request = partial(
        extract_turn,
        model=args.model,
        base_url=args.base_url,
        schema=schema,
        user_suffix=suffix,
        max_tokens=args.max_tokens,
    )

    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    rows = list(map_requests(request, turns, args.workers))
    performance = batch_performance(rows, args.workers, perf_counter() - start)
    failures = Counter(row["error"] for row in rows if row["error"] is not None)
    report = {
        "model": args.model,
        "input": str(args.input.resolve()),
        "generation": {"max_tokens": args.max_tokens, "user_message_suffix": suffix},
        "performance": performance,
        "counts": {
            "turns": len(rows),
            "successful": len(rows) - sum(failures.values()),
            "claims": sum(len(row["claims"] or []) for row in rows),
            "failures_by_type": dict(failures),
        },
    }
    write_jsonl(args.output / CLAIM_EXTRACTION_RESULTS_FILE, rows)
    write_json(args.output / CLAIM_EXTRACTION_REPORT_FILE, report)
    return report


def main():
    """Run the extractor with paths and the exact model ID selected by the caller."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, help="Debate turns in JSONL"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for extraction results",
    )
    parser.add_argument(
        "--model", required=True, help="Exact model ID from LM Studio's /v1/models"
    )
    parser.add_argument("--base-url", default=default_base_url())
    parser.add_argument(
        "--no-think", action="store_true", help="Append Qwen's /no_think marker"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=CLAIM_EXTRACTION_MAX_TOKENS,
        help="Generation token budget for each turn",
    )
    add_worker_argument(parser)
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    try:
        report = run_extraction(args)
    except (AppException, OSError, HTTPException, ValueError) as error:
        parser.exit(1, f"Could not run claim extraction: {error}\n")
    print(json.dumps(report, indent=2))
    if report["counts"]["failures_by_type"]:
        parser.exit(
            1, f"Some turns failed. See {args.output / CLAIM_EXTRACTION_RESULTS_FILE}\n"
        )


if __name__ == "__main__":
    main()

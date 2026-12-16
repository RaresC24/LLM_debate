"""Evaluate one LM Studio model on the verifier's held-out G1 examples."""

import argparse
import json
import sys
from collections import Counter
from functools import partial
from hashlib import file_digest
from http.client import HTTPException
from pathlib import Path
from time import perf_counter

from arena.exceptions.app_exception import AppException
from arena.tuning.constants import (
    DEFAULT_REQUEST_WORKERS,
    EVALUATION_FILE,
    MAX_NEW_TOKENS,
    QWEN_NO_THINK_SUFFIX,
    VERIFIER_EVALUATION_SCHEMA_NAME,
    VERIFIER_PREDICTIONS_FILE,
    VERIFIER_PROGRESS_INTERVAL,
    VERIFIER_REPORT_FILE,
    VERIFIER_SYSTEM_PROMPT,
    VERIFIER_TEMPERATURE,
)
from arena.tuning.paths import data_directory

from .data_util.jsonl import write_jsonl
from .data_util.responses import VerifierResponse
from .evaluate_verifier import load_evaluation_rows, metrics, verifier_messages
from .sft_runtime import parse_verdict, write_json
from .verifier_client import (
    add_worker_argument,
    batch_performance,
    default_base_url,
    describe_request_error,
    inference_timeout,
    map_requests,
    request_answer,
    require_model,
)


def evaluate_row(example, model, base_url, schema, user_suffix):
    """Make one timed request and preserve its raw response or error."""
    messages = verifier_messages(example)
    messages[-1]["content"] += user_suffix
    row = {
        "id": example.id,
        "expected_verdict": example.expected_verdict,
        "predicted_verdict": None,
        "raw_response": None,
        "error": None,
    }
    start = perf_counter()
    try:
        answer = request_answer(
            model, base_url, messages, schema, max_tokens=MAX_NEW_TOKENS
        )
    except (AppException, OSError, HTTPException, ValueError) as error:
        row["error"], row["error_detail"] = describe_request_error(error)
    else:
        row["raw_response"] = answer
        row["predicted_verdict"] = parse_verdict(answer)
        if row["predicted_verdict"] is None:
            row["error"] = "invalid_response"
    row["latency_ms"] = (perf_counter() - start) * 1000
    return row


def evaluate_rows(
    examples,
    model,
    base_url,
    schema,
    *,
    user_suffix="",
    workers=DEFAULT_REQUEST_WORKERS,
):
    """Yield predictions in dataset order even when requests finish out of order."""
    request = partial(
        evaluate_row,
        model=model,
        base_url=base_url,
        schema=schema,
        user_suffix=user_suffix,
    )
    for completed, row in enumerate(map_requests(request, examples, workers), start=1):
        if completed % VERIFIER_PROGRESS_INTERVAL == 0:
            print(
                f"Evaluated {completed}/{len(examples)} claims",
                file=sys.stderr,
                flush=True,
            )
        yield row


def summarize_rows(rows):
    """Score received answers and count failures separately from model output."""
    answered = [row for row in rows if row["raw_response"] is not None]
    invalid = sum(row["error"] == "invalid_response" for row in answered)
    failures = Counter(row["error"] for row in rows if row["raw_response"] is None)
    quality = metrics(answered) if answered else None
    if quality is not None and invalid == len(answered):
        # An entirely malformed run still has a format failure rate and latency.
        quality.update(macro_f1=None, refuted_precision=None, per_label=None)
    return {
        "complete": not failures,
        "counts": {
            "selected": len(rows),
            "answered": len(answered),
            "valid": len(answered) - invalid,
            "invalid": invalid,
            "request_failures": sum(failures.values()),
            "failures_by_type": dict(failures),
        },
        "metrics": quality,
    }


def run_evaluation(args):
    """Check inputs and model availability before reserving the output folder."""
    if args.output.exists():
        raise FileExistsError(f"Output directory already exists: {args.output}")
    path = args.evaluation_file.resolve()
    examples = load_evaluation_rows(path, args.limit)
    with path.open("rb") as source:
        dataset = {
            "path": str(path),
            "sha256": file_digest(source, "sha256").hexdigest(),
        }
    require_model(args.model, args.base_url)

    schema = VerifierResponse.response_format(VERIFIER_EVALUATION_SCHEMA_NAME)
    user_suffix = QWEN_NO_THINK_SUFFIX if args.no_think else ""
    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    rows = list(
        evaluate_rows(
            examples,
            args.model,
            args.base_url,
            schema,
            user_suffix=user_suffix,
            workers=args.workers,
        )
    )
    performance = batch_performance(rows, args.workers, perf_counter() - start)
    report = {
        "backend": "lm_studio",
        "model": args.model,
        "dataset": dataset,
        "limit": args.limit,
        "system_prompt": VERIFIER_SYSTEM_PROMPT,
        "performance": performance,
        "generation": {
            "temperature": VERIFIER_TEMPERATURE,
            "max_tokens": MAX_NEW_TOKENS,
            "stream": False,
            "timeout_seconds": inference_timeout(),
            "user_message_suffix": user_suffix,
            "response_format": schema,
        },
        **summarize_rows(rows),
    }
    write_jsonl(args.output / VERIFIER_PREDICTIONS_FILE, rows)
    write_json(args.output / VERIFIER_REPORT_FILE, report)
    return report


def main():
    """Run a preview or full benchmark using the existing host environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="Exact model ID from LM Studio's /v1/models"
    )
    parser.add_argument(
        "--base-url", default=default_base_url(), help="Server URL without /v1"
    )
    parser.add_argument(
        "--evaluation-file", type=Path, default=data_directory() / EVALUATION_FILE
    )
    parser.add_argument("--limit", type=int, help="Evaluate a prefix of the dataset")
    parser.add_argument(
        "--no-think",
        action="store_true",
        help="Append Qwen's /no_think marker to every prompt",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New directory for benchmark results"
    )
    add_worker_argument(parser)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        report = run_evaluation(args)
    except (AppException, OSError, HTTPException, ValueError) as error:
        parser.exit(1, f"Could not run LM Studio evaluation: {error}\n")
    print(json.dumps(report, indent=2))
    if not report["complete"] or not report["counts"]["valid"]:
        parser.exit(
            1,
            "Benchmark incomplete or no valid predictions. "
            f"See {args.output / VERIFIER_REPORT_FILE}\n",
        )


if __name__ == "__main__":
    main()

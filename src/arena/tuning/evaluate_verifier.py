"""Compare the base and adapted verifier on the same held-out claims."""

import argparse
import json
from collections import Counter
from itertools import islice
from pathlib import Path
from statistics import median
from time import perf_counter

from arena.tuning.constants import ADAPTER_DIR, EVALUATION_FILE, VERIFIER_SYSTEM_PROMPT
from arena.tuning.paths import data_directory

from .data_util.jsonl import read_jsonl, write_jsonl
from .data_util.models import EvaluationExample, VerifierInput
from .data_util.responses import VERDICT_LABELS
from .sft_runtime import (
    generate_answer,
    load_quantized_model,
    load_run,
    parse_verdict,
    prompt_tokens,
    write_json,
)


def metrics(rows):
    """Calculate per-verdict quality, invalid-output, and latency measures.

    Rows without latency were skipped for context length and are excluded from
    quality denominators. A parsed-invalid response remains an evaluated miss.
    """
    evaluated = [row for row in rows if row["latency_ms"] is not None]
    if not evaluated:
        raise ValueError("No held-out claims fit the evaluation context")
    confusion = Counter(
        (row["expected_verdict"], row["predicted_verdict"]) for row in evaluated
    )
    per_label = {}
    for label in VERDICT_LABELS:
        true_positive = confusion[label, label]
        predicted = sum(
            count for (_, actual), count in confusion.items() if actual == label
        )
        expected = sum(count for (gold, _), count in confusion.items() if gold == label)
        per_label[label] = {
            "precision": true_positive / predicted if predicted else 0.0,
            "recall": true_positive / expected if expected else 0.0,
            "f1": 2 * true_positive / (expected + predicted)
            if expected + predicted
            else 0.0,
            "support": expected,
        }
    return {
        "evaluated": len(evaluated),
        "skipped": len(rows) - len(evaluated),
        "invalid_response_rate": sum(
            row["predicted_verdict"] is None for row in evaluated
        )
        / len(evaluated),
        "macro_f1": sum(label["f1"] for label in per_label.values()) / len(per_label),
        "refuted_precision": per_label["Refuted"]["precision"],
        "median_latency_ms": median(row["latency_ms"] for row in evaluated),
        "per_label": per_label,
    }


def evaluate(model, tokenizer, examples, max_length):
    """Yield one timed prediction record for each held-out example.

    Overlong prompts are recorded as skipped; valid-length prompts are sent to
    generation and their answer is parsed into one allowed verdict or None.
    """
    for example, tokens in examples:
        result = {"id": example.id, "expected_verdict": example.expected_verdict}
        if len(tokens) > max_length:
            yield dict(
                result,
                predicted_verdict=None,
                raw_response=None,
                latency_ms=None,
                error="input_exceeds_context",
            )
            continue
        start = perf_counter()
        answer = generate_answer(model, tokenizer, tokens)
        elapsed = (perf_counter() - start) * 1000
        verdict = parse_verdict(answer)
        yield dict(
            result,
            predicted_verdict=verdict,
            raw_response=answer,
            latency_ms=elapsed,
            error=None if verdict is not None else "invalid_response",
        )


def load_evaluation_rows(path, limit):
    """Load the selected G1 prefix in file order before running inference."""
    examples = list(islice(read_jsonl(path, EvaluationExample), limit))
    if not examples:
        raise ValueError(f"The evaluation file is empty: {path}")
    return examples


def verifier_messages(example):
    """Build the training prompt from claim and evidence, without the gold label."""
    verifier_input = VerifierInput(claim=example.claim, evidence=example.evidence)
    return [
        {"role": "system", "content": VERIFIER_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps(
                verifier_input.model_dump(mode="json", exclude_unset=True),
                ensure_ascii=False,
            ),
        },
    ]


def load_examples(path, tokenizer, limit):
    """Tokenize the shared G1 prompts for the Transformers backend."""
    return [
        (example, prompt_tokens(tokenizer, verifier_messages(example)))
        for example in load_evaluation_rows(path, limit)
    ]


def compare_models(output, settings, evaluation_file, limit):
    """Evaluate base and adapter-enabled predictions on the same examples.

    The adapter is temporarily disabled for the baseline pass, then enabled for
    the tuned pass. Both passes share the same loaded base model and tokenizer.
    """
    from peft import PeftModel  # pyright: ignore[reportMissingImports]
    from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]

    adapter = output / ADAPTER_DIR
    tokenizer = AutoTokenizer.from_pretrained(adapter)
    examples = load_examples(evaluation_file, tokenizer, limit)
    model = PeftModel.from_pretrained(
        load_quantized_model(settings["checkpoint"], settings["model_revision"]),
        adapter,
    )
    model.eval()
    max_length = settings["training"]["max_length"]
    with model.disable_adapter():
        base = list(evaluate(model, tokenizer, examples, max_length))
    return base, list(evaluate(model, tokenizer, examples, max_length))


def main():
    """Run evaluation and write per-claim JSONL plus an aggregate JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument(
        "--evaluation-file", type=Path, default=data_directory() / EVALUATION_FILE
    )
    parser.add_argument(
        "--limit", type=int, help="Evaluate a prefix for pipeline checks"
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        output, settings = load_run(args.run_name)
        base, tuned = compare_models(output, settings, args.evaluation_file, args.limit)
        report = {
            "dataset": str(args.evaluation_file),
            "limit": args.limit,
            "base": metrics(base),
            "tuned": metrics(tuned),
        }
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    prefix = "evaluation" if args.limit is None else f"evaluation-preview-{args.limit}"
    write_jsonl(output / f"{prefix}-base.jsonl", base)
    write_jsonl(output / f"{prefix}-tuned.jsonl", tuned)
    write_json(output / f"{prefix}.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

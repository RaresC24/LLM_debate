"""Prepare AVeriTeC verdict training and held-out evaluation data.

Run with python -m arena.tuning.averitec. The upstream dataset is CC BY-NC 4.0.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import cast
from urllib.request import urlopen

from arena.tuning.constants import (
    AVERITEC_CONFLICTING_LABEL,
    AVERITEC_DATA_URL,
    AVERITEC_LABELS,
    DATA_DOWNLOAD_TIMEOUT,
    EVALUATION_FILE,
    PREPARED_TRAIN_FILE,
    VERIFIER_SYSTEM_PROMPT,
)
from arena.tuning.data_util import EvaluationExample, TrainingExample
from arena.tuning.data_util.jsonl import write_jsonl
from arena.tuning.data_util.models import ChatMessage, Evidence, VerifierInput
from arena.tuning.data_util.responses import Verdict, VerifierResponse
from arena.tuning.data_util.selection import normalized_claim
from arena.tuning.paths import data_directory


def load_split(split, source_dir):
    """Load a nonempty AVeriTeC split locally or from the pinned dataset URL.

    ``split`` is normally ``train`` or ``dev``. Pinning the source URL keeps
    future upstream changes from silently changing the source revision.
    """
    if source_dir is None:
        with urlopen(
            f"{AVERITEC_DATA_URL}/{split}.json", timeout=DATA_DOWNLOAD_TIMEOUT
        ) as response:
            records = json.load(response)
    else:
        with (source_dir / f"{split}.json").open(encoding="utf-8") as source:
            records = json.load(source)
    if not isinstance(records, list) or not records:
        raise ValueError(f"{split}.json must contain a nonempty list of records")
    return records


def annotated_evidence(record):
    """Convert AVeriTeC answers into evidence records used by this project.

    Unanswerable and empty answers are omitted. Available questions, answers,
    source URLs, and boolean explanations are preserved as evidence metadata.
    """
    evidence = []
    for question in record["questions"]:
        for answer in question["answers"]:
            if answer["answer_type"].casefold() == "unanswerable":
                continue
            text = answer["answer"].strip()
            if not text:
                continue
            entry = {
                "question": question["question"],
                "answer": text,
                "source_url": answer.get("source_url"),
            }
            if explanation := answer.get("boolean_explanation"):
                entry["boolean_explanation"] = explanation
            evidence.append(entry)
    return evidence


def examples(records, split, excluded_claims):
    """Convert source records into training or held-out evaluation examples.

    For training, a human justification is required and becomes the target
    answer. For dev, the expected verdict is retained for later scoring. Bad,
    conflicting, duplicate, or incomplete records are counted as skipped.
    Returns ``(prepared_rows, skip_reason_counts)``.
    """
    prepared = []
    skipped = Counter()
    for index, record in enumerate(records):
        claim = (record["claim"] or "").strip()
        if not claim:
            skipped["empty claim"] += 1
            continue
        label = record["label"]
        if label == AVERITEC_CONFLICTING_LABEL:
            skipped["conflicting evidence"] += 1
            continue
        if normalized_claim(claim) in excluded_claims:
            skipped["claim also present in dev"] += 1
            continue
        if label not in AVERITEC_LABELS:
            raise ValueError(f"Unknown AVeriTeC label at {split}[{index}]: {label!r}")
        # First normalize both source splits into the project's evaluation shape.
        example = EvaluationExample(
            id=f"averitec-{split}-{index}",
            claim=claim,
            evidence=[
                Evidence.model_validate(item) for item in annotated_evidence(record)
            ],
            expected_verdict=cast(Verdict, AVERITEC_LABELS[label]),
        )
        if split == "train":
            reason = (record["justification"] or "").strip()
            if not reason:
                skipped["empty justification"] += 1
                continue
            verifier_input = VerifierInput(
                claim=example.claim, evidence=example.evidence
            )
            response = VerifierResponse(verdict=example.expected_verdict, reason=reason)
            # Training format stores the expected response as assistant text.
            training_example = TrainingExample(
                id=example.id,
                messages=[
                    ChatMessage(role="system", content=VERIFIER_SYSTEM_PROMPT),
                    ChatMessage(
                        role="user",
                        content=json.dumps(
                            verifier_input.model_dump(mode="json", exclude_unset=True),
                            ensure_ascii=False,
                        ),
                    ),
                    ChatMessage(
                        role="assistant",
                        content=json.dumps(
                            {"verdict": response.verdict, "reason": response.reason},
                            ensure_ascii=False,
                        ),
                    ),
                ],
            )
            prepared.append(training_example)
        else:
            prepared.append(example)
    if not prepared:
        raise ValueError(f"No usable examples in AVeriTeC {split} split")
    return prepared, skipped


def main():
    """Build train.jsonl and g1.jsonl from AVeriTeC source splits.

    Development claims are collected first and excluded from training to avoid
    overlap. The resulting files and skip counts are printed for inspection.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir", type=Path, help="Use local train.json and dev.json"
    )
    parser.add_argument("--output-dir", type=Path, default=data_directory())
    args = parser.parse_args()

    # Read dev first because its claims are held out from the train examples.
    dev_source = load_split("dev", args.source_dir)
    train_source = load_split("train", args.source_dir)
    dev_claims = {normalized_claim(record["claim"] or "") for record in dev_source}
    train_rows, train_skipped = examples(train_source, "train", dev_claims)
    g1_rows, dev_skipped = examples(dev_source, "dev", set())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.output_dir / PREPARED_TRAIN_FILE
    g1_path = args.output_dir / EVALUATION_FILE
    # Persist validated project records as JSONL for the later training steps.
    write_jsonl(train_path, train_rows)
    write_jsonl(g1_path, g1_rows)
    print(f"{train_path}: {len(train_rows)} verdict training examples")
    print(f"{g1_path}: {len(g1_rows)} held-out evaluation examples")
    for split, skipped in (("train", train_skipped), ("dev", dev_skipped)):
        if skipped:
            reasons = ", ".join(
                f"{count} {reason}" for reason, count in sorted(skipped.items())
            )
            print(f"{split} skipped: {reasons}")


if __name__ == "__main__":
    main()

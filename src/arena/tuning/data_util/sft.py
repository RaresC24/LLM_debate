"""Build answer-only training examples and keep evaluation claims separate."""

from hashlib import file_digest

from arena.tuning.constants import (
    EVALUATION_FILE,
    PILOT_FILE,
    TRAIN_FILE,
    VALIDATION_FILE,
)
from arena.tuning.paths import data_directory

from ..sft_runtime import prompt_tokens
from .jsonl import read_jsonl
from .models import EvaluationExample, TrainingExample
from .selection import normalized_claim


def load_rows(source, validation):
    """Load training/validation rows and reject claim leakage.

    Both files are parsed into validated TrainingExample records. Validation
    claims may not overlap training claims, and neither split may contain a
    claim reserved for the G1 evaluation file.
    """
    train_rows = list(read_jsonl(source, TrainingExample))
    val_rows = list(read_jsonl(validation, TrainingExample)) if validation else []
    train_claims = {normalized_claim(row.parse_input().claim) for row in train_rows}
    val_claims = {normalized_claim(row.parse_input().claim) for row in val_rows}
    if not train_rows or (validation and not val_rows):
        raise ValueError(
            "Training and configured validation files must contain examples"
        )
    if train_claims & val_claims:
        raise ValueError("Training and validation contain overlapping claims")
    g1 = data_directory() / EVALUATION_FILE
    if g1.exists():
        held_out = {
            normalized_claim(row.claim) for row in read_jsonl(g1, EvaluationExample)
        }
        if (train_claims | val_claims) & held_out:
            raise ValueError("Training or validation contains held-out G1 claims")
    return train_rows, val_rows


def prepare_tokens(rows, tokenizer, max_length):
    """Turn conversations into token IDs with loss enabled only on answers.

    The system and user messages form the prompt. The assistant message plus
    the tokenizer's end token form the target completion. Overlong examples are
    skipped; if every example is too long, the function raises ValueError.
    """
    if tokenizer.eos_token_id is None:
        raise ValueError("The model tokenizer needs an end-of-turn token")
    examples = []
    for row in rows:
        messages = [message.model_dump() for message in row.messages]
        # Render only the first two turns as the prompt the model will see.
        prefix = prompt_tokens(tokenizer, messages[:2])
        # The assistant text is the expected answer that training should learn.
        completion = tokenizer.encode(messages[2]["content"], add_special_tokens=False)
        # Explicitly teach the model to stop at the end of its answer.
        completion.append(tokenizer.eos_token_id)
        if len(prefix) + len(completion) <= max_length:
            examples.append(
                {
                    "input_ids": prefix + completion,
                    # Zero masks prompt tokens out of loss; one includes answer tokens.
                    "completion_mask": [0] * len(prefix) + [1] * len(completion),
                }
            )
    if not examples:
        raise ValueError(f"No complete examples fit within {max_length} tokens")
    return examples


def file_metadata(path):
    """Return the dataset path and content hash for reproducibility records."""
    with path.open("rb") as source:
        return {"path": str(path), "sha256": file_digest(source, "sha256").hexdigest()}


def training_files(profile, train_file, validation):
    """Choose default dataset paths for smoke/full training, honoring overrides."""
    directory = data_directory()
    default_source = PILOT_FILE if profile == "smoke" else TRAIN_FILE
    if validation is None and profile == "full":
        validation = directory / VALIDATION_FILE
    return train_file or directory / default_source, validation


def prepare_split(rows, tokenizer, max_length, split):
    """Tokenize one named split, allowing an absent validation split."""
    if not rows:
        return None
    tokens = prepare_tokens(rows, tokenizer, max_length)
    print(f"{split} examples: {len(tokens)} of {len(rows)} fit")
    return tokens

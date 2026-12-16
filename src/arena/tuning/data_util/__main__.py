"""Select a pilot training set or split training examples into train and validation."""

import argparse
from pathlib import Path

from arena.tuning.constants import (
    DEFAULT_PILOT_SIZE,
    DEFAULT_VALIDATION_FRACTION,
    PILOT_FILE,
    PREPARED_TRAIN_FILE,
    SEED,
    TRAIN_FILE,
    VALIDATION_FILE,
)
from arena.tuning.paths import data_directory

from . import TrainingExample, select_pilot_examples, split_train_validation
from .jsonl import read_jsonl, write_jsonl


def main():
    """Run the pilot-selection or train/validation-splitting CLI command.

    The selected mode reads validated training conversations, calls the
    corresponding deterministic helper, refuses to overwrite its source, and
    writes the resulting JSONL file or files under the requested output folder.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=data_directory() / PREPARED_TRAIN_FILE
    )
    parser.add_argument("--output-dir", type=Path, default=data_directory())
    parser.add_argument("--seed", type=int, default=SEED)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("pilot").add_argument(
        "--size", type=int, default=DEFAULT_PILOT_SIZE
    )
    modes.add_parser("split").add_argument(
        "--validation-fraction", type=float, default=DEFAULT_VALIDATION_FRACTION
    )
    args = parser.parse_args()

    # Read and validate all rows before deciding which preparation mode to run.
    rows = list(read_jsonl(args.source, TrainingExample))
    if args.mode == "pilot":
        outputs = {PILOT_FILE: select_pilot_examples(rows, args.size, seed=args.seed)}
    else:
        train, validation = split_train_validation(
            rows, args.validation_fraction, seed=args.seed
        )
        outputs = {TRAIN_FILE: train, VALIDATION_FILE: validation}

    paths = {args.output_dir / name: examples for name, examples in outputs.items()}
    # Protect the input file from being replaced by an output with the same path.
    for path in paths:
        if path.resolve() == args.source.resolve():
            parser.error(f"Output would overwrite the source dataset: {path}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path, examples in paths.items():
        write_jsonl(path, examples)
        print(f"{path}: {len(examples)} examples")


if __name__ == "__main__":
    main()

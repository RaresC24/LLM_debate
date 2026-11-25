"""Select a pilot training set or split training examples into train and validation."""

import argparse
from pathlib import Path

from . import TrainingExample, select_pilot_examples, split_train_validation
from .jsonl import read_jsonl, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/averitec/train.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/averitec"))
    parser.add_argument("--seed", type=int, default=42)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("pilot").add_argument("--size", type=int, default=256)
    modes.add_parser("split").add_argument("--validation-fraction", type=float, default=0.1)
    args = parser.parse_args()

    rows = list(read_jsonl(args.source, TrainingExample))
    if args.mode == "pilot":
        outputs = {"pilot.jsonl": select_pilot_examples(rows, args.size, seed=args.seed)}
    else:
        train, validation = split_train_validation(rows, args.validation_fraction, seed=args.seed)
        outputs = {"train_split.jsonl": train, "validation.jsonl": validation}

    paths = {args.output_dir / name: examples for name, examples in outputs.items()}
    for path in paths:
        if path.resolve() == args.source.resolve():
            parser.error(f"Output would overwrite the source dataset: {path}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path, examples in paths.items():
        write_jsonl(path, examples)
        print(f"{path}: {len(examples)} examples")


if __name__ == "__main__":
    main()

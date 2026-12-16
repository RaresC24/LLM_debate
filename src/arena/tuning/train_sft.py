"""Train a QLoRA adapter on validated verifier conversations."""

import argparse
import gc
import json
import math
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from arena.tuning.constants import (
    ADAPTER_DIR,
    DEFAULT_CHECKPOINT,
    DEFAULT_PROFILE,
    LORA_OPTIONS,
    MAX_LENGTH,
    MAX_NEW_TOKENS,
    NF4,
    NF4_CHECK_SIZE,
    NF4_CHECK_TOLERANCE,
    PILOT_FILE,
    RUN_SETTINGS_FILE,
    SEED,
    SMOKE_PREDICTION_FILE,
    TRAIN_FILE,
    TRAINER_STATE_FILE,
    TRAINING_DEFAULTS,
    TRAINING_DEPENDENCIES,
    TRAINING_METRICS_FILE,
    TRAINING_PROFILES,
    VALIDATION_FILE,
)
from arena.tuning.paths import data_directory

from .data_util.sft import file_metadata, load_rows, prepare_split, training_files
from .sft_runtime import (
    generate_answer,
    load_quantized_model,
    parse_verdict,
    run_directory,
    write_json,
)


def check_gpu():
    """Fail early unless CUDA, bfloat16, and a real bitsandbytes NF4 op work.

    This verifies the core GPU capability needed by the configured QLoRA run;
    it does not download the model or perform training.
    """
    import bitsandbytes as bnb  # pyright: ignore[reportMissingImports]
    import torch  # pyright: ignore[reportMissingImports]

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Check Docker's WSL 2 backend and GPU reservation."
        )
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "This training configuration requires a GPU that supports bfloat16."
        )
    values = torch.linspace(-1, 1, NF4_CHECK_SIZE, device="cuda", dtype=torch.bfloat16)
    packed, state = bnb.functional.quantize_4bit(values, quant_type=NF4)
    restored = bnb.functional.dequantize_4bit(packed, quant_state=state).reshape_as(
        values
    )
    if not torch.allclose(restored, values, atol=NF4_CHECK_TOLERANCE, rtol=0):
        raise RuntimeError("The GPU NF4 round trip produced unexpected values.")
    print(
        f"GPU: {torch.cuda.get_device_name(0)} | "
        f"PyTorch CUDA: {torch.version.cuda} | NF4 check passed"
    )


def previous_run(output, resume):
    """Validate run-folder reuse and load settings for checkpoint resumption.

    A fresh run must use a new directory. A resumed run must point to a
    checkpoint directly inside its run folder and cannot already have a final
    adapter saved.
    """
    if resume is None:
        if output.exists():
            raise ValueError(
                f"Run already exists: {output}. "
                "Choose a new name or resume a checkpoint."
            )
        return None

    if (
        resume.resolve().parent != output.resolve()
        or not (resume / TRAINER_STATE_FILE).is_file()
    ):
        raise ValueError("Resume from a checkpoint directory inside the named run")
    if (output / ADAPTER_DIR).exists():
        raise ValueError(
            "This run already has a final adapter. Use a new run for further training."
        )
    return json.loads((output / RUN_SETTINGS_FILE).read_text(encoding="utf-8"))


def load_tokenizer(checkpoint, revision, max_length):
    """Load the model tokenizer and pin it to the resolved model commit.

    The requested training sequence length plus the generation allowance must
    fit the model's context window. Returns the tokenizer and resolved commit.
    """
    from transformers import AutoConfig, AutoTokenizer  # pyright: ignore[reportMissingImports]

    config = AutoConfig.from_pretrained(checkpoint, revision=revision)
    required_context = max_length + MAX_NEW_TOKENS
    if required_context > getattr(config, "max_position_embeddings", required_context):
        raise ValueError(
            "Maximum length leaves insufficient space for generation "
            "in this model's context"
        )
    return AutoTokenizer.from_pretrained(
        checkpoint, revision=config._commit_hash
    ), config._commit_hash


def trainer_config(args, output, has_validation):
    """Combine shared training defaults with the chosen profile's settings."""
    from trl import SFTConfig  # pyright: ignore[reportMissingImports]

    return SFTConfig(
        **TRAINING_DEFAULTS,
        **TRAINING_PROFILES[args.profile],
        output_dir=str(output),
        max_length=args.max_length,
        eval_strategy="epoch" if has_validation else "no",
        logging_dir=str(output / "logs"),
    )


def configure_run(args, output, previous, revision, options, datasets):
    """Record the exact model, data, LoRA, library, and trainer settings.

    On resume, the new configuration must match the saved one so a checkpoint
    cannot silently continue with a different dataset or recipe.
    """
    settings = {
        "checkpoint": args.checkpoint,
        "model_revision": revision,
        "profile": args.profile,
        "data": datasets,
        "lora": LORA_OPTIONS,
        "training": options.to_dict(),
        "versions": {package: version(package) for package in TRAINING_DEPENDENCIES},
    }
    if previous is not None and previous != json.loads(json.dumps(settings)):
        raise ValueError(
            "Resume requires the original training settings, datasets, and "
            "dependency versions"
        )
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / RUN_SETTINGS_FILE, settings)


def train_adapter(
    args, revision, tokenizer, options, train_tokens, val_tokens, destination
):
    """Run TRL supervised fine-tuning and save the resulting LoRA adapter.

    The base model is loaded in 4-bit, and PEFT adds trainable low-rank adapter
    weights. Loss must be finite; smoke training must reach its requested step
    count. Returns Trainer's metrics dictionary.
    """
    from datasets import Dataset  # pyright: ignore[reportMissingImports]
    from peft import LoraConfig  # pyright: ignore[reportMissingImports]
    from trl import SFTTrainer  # pyright: ignore[reportMissingImports]

    model = load_quantized_model(args.checkpoint, revision)
    model.config.use_cache = False
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=options,
        train_dataset=Dataset.from_list(train_tokens),
        eval_dataset=Dataset.from_list(val_tokens) if val_tokens else None,
        peft_config=LoraConfig(**LORA_OPTIONS),
    )
    resume = args.resume_from_checkpoint
    result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
    if not math.isfinite(result.training_loss) or not all(map(math.isfinite, losses)):
        raise RuntimeError("Training produced nonfinite loss")
    if options.max_steps > 0 and result.global_step != options.max_steps:
        raise RuntimeError(
            f"Expected {options.max_steps} optimizer steps, got {result.global_step}"
        )
    trainer.save_model(str(destination))
    tokenizer.save_pretrained(destination)
    return result.metrics


def smoke_prediction(checkpoint, revision, destination, tokenizer, sample):
    """Reload a just-saved adapter and verify it can generate a nonempty answer.

    ``sample`` supplies prompt and target tokens; only the prompt portion is
    used for generation. The result includes raw text and any parsed verdict.
    """
    import torch  # pyright: ignore[reportMissingImports]
    from peft import PeftModel  # pyright: ignore[reportMissingImports]

    gc.collect()
    torch.cuda.empty_cache()
    model = PeftModel.from_pretrained(
        load_quantized_model(checkpoint, revision), destination
    )
    model.eval()
    prompt = sample["input_ids"][: sample["completion_mask"].count(0)]
    answer = generate_answer(model, tokenizer, prompt)
    if not answer:
        raise RuntimeError("The reloaded adapter returned an empty answer")
    return {"prediction": answer, "parsed_verdict": parse_verdict(answer)}


def train(args):
    """Coordinate one end-to-end run: data, GPU, tokenizer, training, and saves.

    This is the high-level workflow. Smaller helpers handle checks and model
    operations so the sequence of training steps stays visible here.
    """
    from transformers import set_seed  # pyright: ignore[reportMissingImports]

    # Resolve the run folder and verify that a fresh/resumed run is valid.
    output = run_directory(args.run_name)
    previous = previous_run(output, args.resume_from_checkpoint)
    revision = args.revision or (previous["model_revision"] if previous else None)
    # Pick the profile's default files, then validate rows and leakage.
    source, validation = training_files(
        args.profile, args.train_file, args.validation_file
    )
    rows, val_rows = load_rows(source, validation)
    # Catch GPU setup problems before downloading/loading a large model.
    check_gpu()
    set_seed(SEED)
    tokenizer, revision = load_tokenizer(args.checkpoint, revision, args.max_length)
    train_tokens = prepare_split(rows, tokenizer, args.max_length, "Training")
    if not train_tokens:
        raise ValueError("No training examples fit the configured maximum length")
    val_tokens = prepare_split(val_rows, tokenizer, args.max_length, "Validation")
    datasets = {
        "train": file_metadata(source),
        "validation": file_metadata(validation) if validation else None,
    }
    datasets["train"].update(
        rows=len(train_tokens), skipped=len(rows) - len(train_tokens)
    )
    if validation and val_tokens:
        datasets["validation"].update(
            rows=len(val_tokens), skipped=len(val_rows) - len(val_tokens)
        )

    options = trainer_config(args, output, bool(val_tokens))
    configure_run(args, output, previous, revision, options, datasets)
    adapter = output / ADAPTER_DIR
    # Train into a staging directory so a failed run can't look finished.
    with TemporaryDirectory(prefix="save-", dir=output) as temporary:
        staged = Path(temporary) / ADAPTER_DIR
        metrics = train_adapter(
            args, revision, tokenizer, options, train_tokens, val_tokens, staged
        )
        if args.profile == "smoke":
            sample = (val_tokens or train_tokens)[0]
            prediction = smoke_prediction(
                args.checkpoint, revision, staged, tokenizer, sample
            )
            write_json(output / SMOKE_PREDICTION_FILE, prediction)
        write_json(output / TRAINING_METRICS_FILE, metrics)
        staged.rename(adapter)
    print(f"Saved adapter: {adapter}")


def check(*, data_only=False):
    """Validate the prepared data, plus GPU/NF4 support by default."""
    if not data_only:
        check_gpu()
    directory = data_directory()
    rows, validation = load_rows(directory / TRAIN_FILE, directory / VALIDATION_FILE)
    pilot, _ = load_rows(directory / PILOT_FILE, None)
    print(
        f"Validated {len(rows)} training, {len(validation)} validation, "
        f"and {len(pilot)} pilot rows"
    )


def main():
    """Parse the check/train command and report expected failures cleanly."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check_command = commands.add_parser(
        "check", help="Check CUDA, NF4 quantization, and prepared data"
    )
    check_command.add_argument(
        "--data-only",
        action="store_true",
        help="Validate the prepared data without importing GPU libraries",
    )
    command = commands.add_parser("train")
    command.add_argument(
        "--profile", choices=TRAINING_PROFILES, default=DEFAULT_PROFILE
    )
    command.add_argument("--run-name", required=True)
    command.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    command.add_argument("--revision", help="Hugging Face model revision")
    command.add_argument("--train-file", type=Path)
    command.add_argument("--validation-file", type=Path)
    command.add_argument("--max-length", type=int, default=MAX_LENGTH)
    command.add_argument("--resume-from-checkpoint", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "check":
            check(data_only=args.data_only)
        else:
            if args.max_length < 1:
                parser.error("--max-length must be positive")
            train(args)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

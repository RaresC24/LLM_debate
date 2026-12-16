"""Merge a QLoRA adapter and export a Q4_K_M GGUF for local inference."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from arena.tuning.constants import (
    ADAPTER_DIR,
    GGUF_CONVERTER,
    GGUF_QUANTIZATION,
    GGUF_QUANTIZER,
)

from .sft_runtime import load_run


def export(run_name):
    """Merge a finished adapter into its base model and export quantized GGUF.

    Conversion happens in a temporary workspace. The final GGUF is moved into
    the run folder only after conversion and quantization both succeed.
    """
    import torch  # pyright: ignore[reportMissingImports]
    from peft import PeftModel  # pyright: ignore[reportMissingImports]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # pyright: ignore[reportMissingImports]

    output, settings = load_run(run_name)
    destination = output / f"{run_name}-{GGUF_QUANTIZATION}.gguf"
    if destination.exists():
        raise FileExistsError(f"GGUF already exists: {destination}")
    if not Path(GGUF_CONVERTER).is_file():
        raise FileNotFoundError("Run export_verifier inside the sft Docker image")
    adapter = output / ADAPTER_DIR
    with TemporaryDirectory(prefix="export-", dir=output) as temporary:
        workspace = Path(temporary)
        merged_path = workspace / "merged"
        model = AutoModelForCausalLM.from_pretrained(
            settings["checkpoint"],
            revision=settings["model_revision"],
            dtype=torch.bfloat16,
        )
        merged = PeftModel.from_pretrained(model, adapter).merge_and_unload(
            safe_merge=True
        )
        merged.save_pretrained(merged_path)
        AutoTokenizer.from_pretrained(adapter).save_pretrained(merged_path)
        del merged, model

        unquantized = workspace / "merged-bf16.gguf"
        quantized = workspace / destination.name
        subprocess.run(
            [
                sys.executable,
                GGUF_CONVERTER,
                str(merged_path),
                "--outtype",
                "bf16",
                "--outfile",
                str(unquantized),
            ],
            check=True,
        )
        subprocess.run(
            [GGUF_QUANTIZER, str(unquantized), str(quantized), GGUF_QUANTIZATION],
            check=True,
        )
        quantized.replace(destination)
    return destination


def main():
    """Parse --run-name, export that run, and print the resulting file path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()
    try:
        print(f"Exported {export(args.run_name)}")
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

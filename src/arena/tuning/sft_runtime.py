"""Model and artifact helpers for verifier training and evaluation."""

import json
import re

from arena.tuning.constants import (
    ADAPTER_DIR,
    ADAPTER_WEIGHTS_FILE,
    MAX_NEW_TOKENS,
    NF4,
    RUN_NAME_PATTERN,
    RUN_SETTINGS_FILE,
)
from arena.tuning.paths import runs_directory

from .data_util.responses import VerifierResponse


def run_directory(name):
    """Resolve one safe run name to its directory under ARENA_RUNS_DIR."""
    if not re.fullmatch(RUN_NAME_PATTERN, name):
        raise ValueError("Run name must use lowercase letters, digits, or hyphens")
    return runs_directory() / name


def load_run(name):
    """Load a finished run's settings after confirming adapter weights exist.

    Returns ``(run_directory, settings_dict)``. A missing adapter is treated as
    an incomplete run so evaluation/export cannot accidentally use it.
    """
    directory = run_directory(name)
    adapter = directory / ADAPTER_DIR
    if not (adapter / ADAPTER_WEIGHTS_FILE).is_file():
        raise ValueError(f"No finished adapter in {adapter}")
    return directory, json.loads(
        (directory / RUN_SETTINGS_FILE).read_text(encoding="utf-8")
    )


def write_json(path, value):
    """Save a Python value as readable UTF-8 JSON with a final newline."""
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def load_quantized_model(checkpoint, revision):
    """Load a causal language model on GPU in 4-bit NF4 for QLoRA/inference.

    ``checkpoint`` identifies the model repository or local model folder;
    ``revision`` pins a specific model version. The model weights are stored in
    NF4 while matrix calculations use bfloat16 to reduce GPU memory use.
    """
    import torch  # pyright: ignore[reportMissingImports]
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig  # pyright: ignore[reportMissingImports]

    return AutoModelForCausalLM.from_pretrained(
        checkpoint,
        revision=revision,
        dtype=torch.bfloat16,
        device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=NF4,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )


def prompt_tokens(tokenizer, messages):
    """Render role-labelled chat messages into the model's prompt token IDs."""
    return tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )


def generate_answer(model, tokenizer, token_ids, max_new_tokens=MAX_NEW_TOKENS):
    """Generate a deterministic continuation and return only its decoded text.

    The input is one already-tokenized prompt. No gradients are computed, and
    generated tokens are sliced away from the prompt before decoding.
    """
    import torch  # pyright: ignore[reportMissingImports]

    input_ids = torch.tensor([token_ids], device=model.device)
    with torch.inference_mode():
        output = model.generate(
            input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.decode(
        output[0, len(token_ids) :], skip_special_tokens=True
    ).strip()


def parse_verdict(answer):
    """Return a validated verdict string, or None for malformed answer JSON."""
    try:
        return VerifierResponse.model_validate_json(answer).verdict
    except ValueError:
        return None

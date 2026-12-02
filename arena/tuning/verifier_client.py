"""HTTP calls shared by the verifier smoke command and LM Studio benchmark."""

import json
from urllib.request import Request, urlopen

from constants import (
    CHAT_COMPLETIONS_PATH, INFERENCE_TIMEOUT, MODELS_PATH, VERIFIER_TEMPERATURE,
)


def list_model_ids(base_url, timeout=INFERENCE_TIMEOUT):
    """Return the exact model IDs advertised by LM Studio."""
    with urlopen(base_url.rstrip("/") + MODELS_PATH, timeout=timeout) as response:
        body = json.load(response)
    if not isinstance(body, dict) or not isinstance(body.get("data"), list):
        raise ValueError("LM Studio returned an invalid model list")

    model_ids = []
    for model in body["data"]:
        if not isinstance(model, dict) or not isinstance(model.get("id"), str):
            raise ValueError("LM Studio returned an entry without a model ID")
        model_ids.append(model["id"])
    return model_ids


def request_answer(model, base_url, messages, response_format, timeout=INFERENCE_TIMEOUT, *, max_tokens=None):
    """Return the raw assistant text so callers can validate their own schema."""
    payload = {
        "model": model,
        "stream": False,
        "response_format": response_format,
        "temperature": VERIFIER_TEMPERATURE,
        "messages": messages,
    }
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    request = Request(
        base_url.rstrip("/") + CHAT_COMPLETIONS_PATH,
        json.dumps(payload).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=timeout) as response:
        body = json.load(response)
    try:
        content = body["choices"][0]["message"]["content"]
    except (IndexError, KeyError, TypeError) as error:
        raise ValueError("LM Studio returned no assistant message content") from error
    if not isinstance(content, str):
        raise ValueError("LM Studio assistant message content must be text")
    return content

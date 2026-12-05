"""LM Studio HTTP calls and shared controls for inference batches."""

import json
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from constants import (
    CHAT_COMPLETIONS_PATH, DEFAULT_REQUEST_WORKERS, INFERENCE_TIMEOUT, MODELS_PATH,
    REQUEST_WORKER_COUNTS, VERIFIER_TEMPERATURE,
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


def require_model(model, base_url):
    """Fail before a batch starts if LM Studio does not advertise the model."""
    available = list_model_ids(base_url)
    if model not in available:
        ids = ", ".join(available) or "(none)"
        raise ValueError(f"LM Studio did not list model {model!r}. Available IDs: {ids}")


def describe_request_error(error):
    """Distinguish a server rejection, a timeout, and other request failures."""
    if isinstance(error, HTTPError):
        error.close()
        return "http_error", f"HTTP {error.code}: {error.reason}"
    if isinstance(error, URLError):
        error = error.reason
    category = "timeout" if isinstance(error, TimeoutError) else "request_error"
    return category, str(error)


def add_worker_argument(parser):
    """Expose the same worker settings on both batch commands."""
    parser.add_argument(
        "--workers", type=int, choices=REQUEST_WORKER_COUNTS,
        default=DEFAULT_REQUEST_WORKERS, help="Maximum concurrent LM Studio requests (default: 1)",
    )


def map_requests(request, items, workers):
    """Run at most workers requests at once and yield results in input order."""
    if workers == DEFAULT_REQUEST_WORKERS:
        yield from map(request, items)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(request, items)


def batch_performance(rows, workers, elapsed_seconds):
    """Report batch throughput and latency across all attempted requests."""
    return {
        "workers": workers,
        "elapsed_seconds": elapsed_seconds,
        "requests_per_second": len(rows) / elapsed_seconds if elapsed_seconds else None,
        "median_request_latency_ms": median(row["latency_ms"] for row in rows),
    }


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

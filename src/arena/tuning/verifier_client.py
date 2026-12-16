"""LM Studio HTTP calls and shared controls for inference batches."""

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from urllib.error import URLError

import httpx

from arena.config.settings import get_settings
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.http_client import HttpClient
from arena.helper.llm_client import LlmClient
from arena.models.http import HttpMethod
from arena.models.llm import LlmMessageModel, LlmResponseFormatModel
from arena.tuning.constants import (
    BASE_URL_ENV,
    DEFAULT_BASE_URL,
    DEFAULT_REQUEST_WORKERS,
    INFERENCE_TIMEOUT,
    REQUEST_WORKER_COUNTS,
    VERIFIER_TEMPERATURE,
)


def default_base_url() -> str:
    """Use the legacy LM Studio override, shared settings, or the branch default."""
    settings = get_settings().llm
    return os.getenv(BASE_URL_ENV) or (
        settings.base_url
        if "base_url" in settings.model_fields_set
        else DEFAULT_BASE_URL
    )


def api_base_url(base_url: str) -> str:
    """Accept legacy server origins as well as OpenAI-compatible /v1 URLs."""
    base_url = base_url.rstrip("/")
    return base_url if base_url.endswith("/v1") else f"{base_url}/v1"


async def _list_model_ids(base_url: str, timeout_seconds: float) -> list[str]:
    settings = get_settings()
    http = HttpClient(settings.http_client)
    try:
        response = await http.send_request(
            HttpMethod.GET,
            f"{api_base_url(base_url)}/models",
            bearer_token=settings.llm.api_key,
            timeout_seconds=timeout_seconds,
        )
    finally:
        await http.close()
    body = response.json_body
    if not isinstance(body, dict) or not isinstance(body.get("data"), list):
        raise ValueError("LM Studio returned an invalid model list")

    model_ids = []
    for model in body["data"]:
        if not isinstance(model, dict) or not isinstance(model.get("id"), str):
            raise ValueError("LM Studio returned an entry without a model ID")
        model_ids.append(model["id"])
    return model_ids


def list_model_ids(base_url, timeout=None):
    """Return the exact model IDs advertised by LM Studio."""
    return asyncio.run(
        _list_model_ids(base_url, inference_timeout() if timeout is None else timeout)
    )


def inference_timeout() -> float:
    settings = get_settings().llm
    if "timeout_seconds" in settings.model_fields_set:
        return settings.timeout_seconds
    return INFERENCE_TIMEOUT


def require_model(model, base_url):
    """Fail before a batch starts if LM Studio does not advertise the model."""
    available = list_model_ids(base_url)
    if model not in available:
        ids = ", ".join(available) or "(none)"
        raise ValueError(
            f"LM Studio did not list model {model!r}. Available IDs: {ids}"
        )


def describe_request_error(error):
    """Distinguish a server rejection, a timeout, and other request failures."""
    if isinstance(error, AppException):
        if error.error_code is AppErrorCode.LLM_OUTPUT_INVALID:
            return "invalid_response", str(error)
        for detail in error.details or ():
            if "status_code" in detail:
                return "http_error", f"HTTP {detail['status_code']}: {error}"
        if isinstance(error.__cause__, httpx.TimeoutException):
            return "timeout", str(error.__cause__) or str(error)
    if isinstance(error, URLError):
        error = error.reason
    category = "timeout" if isinstance(error, TimeoutError) else "request_error"
    return category, str(error)


def add_worker_argument(parser):
    """Expose the same worker settings on both batch commands."""
    parser.add_argument(
        "--workers",
        type=int,
        choices=REQUEST_WORKER_COUNTS,
        default=DEFAULT_REQUEST_WORKERS,
        help="Maximum concurrent LM Studio requests (default: 1)",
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


async def _request_answer(
    model, base_url, messages, response_format, timeout_seconds, max_tokens
) -> str:
    settings = get_settings()
    request_timeout = (
        inference_timeout() if timeout_seconds is None else timeout_seconds
    )
    llm_settings = settings.llm.model_copy(
        update={"base_url": api_base_url(base_url), "timeout_seconds": request_timeout}
    )
    http = HttpClient(settings.http_client)
    try:
        return await LlmClient(llm_settings, http).complete(
            model,
            [LlmMessageModel.model_validate(message) for message in messages],
            temperature=VERIFIER_TEMPERATURE,
            response_format=LlmResponseFormatModel.model_validate(response_format),
            max_tokens=max_tokens,
            retry_transient_errors=False,
        )
    finally:
        await http.close()


def request_answer(
    model, base_url, messages, response_format, timeout=None, *, max_tokens=None
):
    """Use the shared model client, leaving reply validation to the batch caller."""
    return asyncio.run(
        _request_answer(model, base_url, messages, response_format, timeout, max_tokens)
    )

import json
from collections.abc import Callable

import httpx
import pytest
from pydantic import BaseModel

from arena.config.settings import HttpClientSettings, LlmSettings
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.http_client import HttpClient
from arena.helper.llm_client import LlmClient
from arena.verifier.llm import (
    FaultyBackend,
    LlmClientBackend,
    MockBackend,
    StructuredModel,
    StructuredOutputError,
    extract_json,
    rides_out,
)

HI = [{"role": "user", "content": "hi"}]
CONTENT_MODES = ("bad_json", "wrong_schema", "empty", "no_text")
SERVER_MODES = ("timeout", "unreachable")


class Answer(BaseModel):
    value: int


def test_the_failure_modes_are_all_covered():
    assert set(CONTENT_MODES + SERVER_MODES) == set(FaultyBackend.MODES)


def test_extract_json_strips_think_block_and_fence():
    raw = '<think>hmm</think>\nSure:\n```json\n{"value": 1}\n```'
    assert extract_json(raw) == '{"value": 1}'


def test_extract_json_without_object():
    with pytest.raises(ValueError):
        extract_json("sorry, I can't do that")


@pytest.mark.asyncio
async def test_structured_model_shows_the_error_and_retries():
    backend = MockBackend(['{"value": "x"}', '{"value": 2}'])
    assert (await StructuredModel(backend, Answer).generate(HI)).value == 2
    assert [m["role"] for m in backend.calls[1]] == ["user", "assistant", "user"]
    assert "not valid JSON" in backend.calls[1][-1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", CONTENT_MODES)
async def test_a_bad_answer_is_asked_for_three_times(mode):
    backend = FaultyBackend(mode)
    with pytest.raises(StructuredOutputError):
        await StructuredModel(backend, Answer).generate(HI)
    assert backend.calls == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", SERVER_MODES)
async def test_a_server_that_is_down_or_timing_out_is_not_asked_again(mode):
    # the HTTP client already retried a timeout; asking again would only wait longer
    backend = FaultyBackend(mode)
    with pytest.raises(StructuredOutputError):
        await StructuredModel(backend, Answer).generate(HI)
    assert backend.calls == 1


@pytest.mark.asyncio
async def test_a_wrong_model_name_is_loud():
    backend = FaultyBackend("bad_model")
    with pytest.raises(AppException) as raised:
        await StructuredModel(backend, Answer).generate(HI)
    assert raised.value.error_code is AppErrorCode.EXTERNAL_REQUEST_FAILED
    assert backend.calls == 1


@pytest.mark.parametrize(
    "error, ridden_out",
    [
        (AppException(AppErrorCode.EXTERNAL_SERVICE_UNREACHABLE), True),
        (AppException(AppErrorCode.LLM_OUTPUT_INVALID), True),
        (AppException(AppErrorCode.EXTERNAL_REQUEST_FAILED), True),  # a timeout
        (
            AppException(
                AppErrorCode.EXTERNAL_REQUEST_FAILED, details=[{"status_code": 503}]
            ),
            True,
        ),
        (
            AppException(
                AppErrorCode.EXTERNAL_REQUEST_FAILED, details=[{"status_code": 404}]
            ),
            False,
        ),
        (AppException(AppErrorCode.EXTERNAL_REQUEST_UNAUTHORIZED), False),
        (AppException(AppErrorCode.INTERNAL_ERROR), False),
    ],
)
def test_which_errors_the_verifier_rides_out(error, ridden_out):
    assert rides_out(error) is ridden_out


@pytest.mark.asyncio
async def test_structured_model_passes_think_to_the_backend():
    backend = MockBackend(['{"value": 1}'])
    await StructuredModel(backend, Answer).generate(HI, think=False)
    assert backend.options == [{"temperature": 0.0, "think": False}]


def llm_client(handler: Callable[[httpx.Request], httpx.Response]) -> LlmClient:
    """A real LlmClient over a fake transport, as main's own tests build it."""
    http_client = HttpClient(
        HttpClientSettings(), transport=httpx.MockTransport(handler)
    )
    return LlmClient(LlmSettings(base_url="http://models.test/v1"), http_client)


@pytest.mark.asyncio
@pytest.mark.parametrize("think, effort", [(False, "none"), (True, None), (None, None)])
async def test_the_backend_sends_the_chat_through_llm_client(think, effort):
    sent: list[dict] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    backend = LlmClientBackend(llm_client(answer), "qwen3:8b")
    messages = [
        {"role": "system", "content": "Check the claim."},
        {"role": "user", "content": "The sky is green."},
    ]
    assert await backend.complete(messages, temperature=0.7, think=think) == "ok"
    [body] = sent
    assert body["model"] == "qwen3:8b" and body["temperature"] == 0.7
    assert body["messages"] == messages
    assert body.get("reasoning_effort") == effort  # "none": Qwen3's thinking off
    assert "response_format" not in body  # schema mode made Qwen3 run away


@pytest.mark.asyncio
async def test_a_dead_model_server_reaches_the_verifier_as_unreachable():
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    backend = LlmClientBackend(llm_client(refuse), "qwen3:8b")
    with pytest.raises(AppException) as raised:
        await backend.complete(HI)
    assert raised.value.error_code is AppErrorCode.EXTERNAL_SERVICE_UNREACHABLE
    assert rides_out(raised.value)


@pytest.mark.asyncio
async def test_the_error_says_how_many_tries_were_made():
    with pytest.raises(StructuredOutputError, match="after 1 try:"):
        await StructuredModel(FaultyBackend("timeout"), Answer).generate(HI)
    with pytest.raises(StructuredOutputError, match="after 3 tries:"):
        await StructuredModel(FaultyBackend("bad_json"), Answer).generate(HI)

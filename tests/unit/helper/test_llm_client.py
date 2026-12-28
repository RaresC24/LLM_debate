import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from pydantic import BaseModel, Field, SecretStr

from arena.config.settings import HttpClientSettings, LlmSettings
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.http_client import HttpClient
from arena.helper.llm_client import LLM_MAX_OUTPUT_ATTEMPTS, LlmClient
from arena.helper.telemetry import TraceRecorder
from arena.models.llm import LlmMessageModel, LlmMessageRole
from arena.models.telemetry import SpanKind, SpanModel, SpanStatus

SLEEP_PATH = "arena.helper.http_client.asyncio.sleep"
LLM_BASE_URL = "http://models.test/v1/"
CHAT_COMPLETIONS_URL = "http://models.test/v1/chat/completions"
MODEL_NAME = "debater-model"


class FakeVerdictModel(BaseModel):
    label: str = Field(description="Verdict label")
    confidence: float = Field(description="Confidence of the verdict")


def build_llm_messages() -> list[LlmMessageModel]:
    return [
        LlmMessageModel(role=LlmMessageRole.SYSTEM, content="Check the claim."),
        LlmMessageModel(role=LlmMessageRole.USER, content="The sky is green."),
    ]


def build_chat_completion(answer_text: str | None) -> dict[str, Any]:
    return {"choices": [{"message": {"role": "assistant", "content": answer_text}}]}


def build_llm_client(
    handler: Callable[[httpx.Request], httpx.Response],
    api_key: SecretStr | None = None,
    trace_recorder: TraceRecorder | None = None,
) -> LlmClient:
    http_client = HttpClient(
        HttpClientSettings(), transport=httpx.MockTransport(handler)
    )
    return LlmClient(
        LlmSettings(base_url=LLM_BASE_URL, api_key=api_key),
        http_client,
        trace_recorder,
    )


class TestLlmClient:
    @pytest.fixture(autouse=True)
    def sleep_mock(self) -> Iterator[AsyncMock]:
        with patch(SLEEP_PATH, new=AsyncMock()) as sleep_mock:
            yield sleep_mock

    @pytest.mark.asyncio
    async def test_complete_returns_the_answer_text(self) -> None:
        sent_requests: list[httpx.Request] = []

        def answer(request: httpx.Request) -> httpx.Response:
            sent_requests.append(request)
            return httpx.Response(200, json=build_chat_completion("Refuted."))

        answer_text = await build_llm_client(
            answer, api_key=SecretStr("fake-key")
        ).complete(MODEL_NAME, build_llm_messages(), temperature=0.0, seed=7)

        assert answer_text == "Refuted."
        assert str(sent_requests[0].url) == CHAT_COMPLETIONS_URL
        assert sent_requests[0].headers["Authorization"] == "Bearer fake-key"
        request_body = json.loads(sent_requests[0].content)
        assert request_body["model"] == MODEL_NAME
        assert request_body["temperature"] == 0.0
        assert request_body["seed"] == 7
        assert request_body["messages"][0] == {
            "role": "system",
            "content": "Check the claim.",
        }
        assert "response_format" not in request_body
        assert "reasoning_effort" not in request_body

    @pytest.mark.asyncio
    async def test_complete_sends_the_reasoning_effort(self) -> None:
        sent_requests: list[httpx.Request] = []

        def answer(request: httpx.Request) -> httpx.Response:
            sent_requests.append(request)
            return httpx.Response(200, json=build_chat_completion("Refuted."))

        # Ollama ignores Qwen3's "/no_think"; only reasoning_effort "none" turns its
        # thinking off
        await build_llm_client(answer).complete(
            MODEL_NAME, build_llm_messages(), reasoning_effort="none"
        )

        assert json.loads(sent_requests[0].content)["reasoning_effort"] == "none"

    @pytest.mark.asyncio
    async def test_complete_structured_returns_the_validated_answer(self) -> None:
        sent_requests: list[httpx.Request] = []

        def answer(request: httpx.Request) -> httpx.Response:
            sent_requests.append(request)
            return httpx.Response(
                200,
                json=build_chat_completion('{"label": "Refuted", "confidence": 0.9}'),
            )

        fake_verdict_model = await build_llm_client(answer).complete_structured(
            FakeVerdictModel, MODEL_NAME, build_llm_messages()
        )

        assert fake_verdict_model == FakeVerdictModel(label="Refuted", confidence=0.9)
        response_format = json.loads(sent_requests[0].content)["response_format"]
        assert response_format["type"] == "json_schema"
        assert response_format["json_schema"]["name"] == "FakeVerdictModel"
        assert response_format["json_schema"]["schema"] == (
            FakeVerdictModel.model_json_schema()
        )

    @pytest.mark.asyncio
    async def test_complete_structured_asks_again_when_the_answer_is_invalid(
        self,
    ) -> None:
        answer_texts = iter(["not json", '{"label": "Supported", "confidence": 1}'])

        def answer(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=build_chat_completion(next(answer_texts)))

        fake_verdict_model = await build_llm_client(answer).complete_structured(
            FakeVerdictModel, MODEL_NAME, build_llm_messages()
        )

        assert fake_verdict_model.label == "Supported"

    @pytest.mark.asyncio
    async def test_complete_structured_changes_the_seed_when_it_asks_again(
        self,
    ) -> None:
        sent_seeds: list[int] = []
        answer_texts = iter(["not json", '{"label": "Supported", "confidence": 1}'])

        def answer(request: httpx.Request) -> httpx.Response:
            sent_seeds.append(json.loads(request.content)["seed"])
            return httpx.Response(200, json=build_chat_completion(next(answer_texts)))

        await build_llm_client(answer).complete_structured(
            FakeVerdictModel, MODEL_NAME, build_llm_messages(), seed=7
        )

        assert sent_seeds == [7, 8]

    @pytest.mark.asyncio
    async def test_complete_structured_raises_llm_output_invalid_after_the_attempts(
        self,
    ) -> None:
        sent_requests: list[httpx.Request] = []

        def answer(request: httpx.Request) -> httpx.Response:
            sent_requests.append(request)
            return httpx.Response(200, json=build_chat_completion('{"label": 3}'))

        with pytest.raises(AppException) as error:
            await build_llm_client(answer).complete_structured(
                FakeVerdictModel, MODEL_NAME, build_llm_messages()
            )

        assert error.value.error_code == AppErrorCode.LLM_OUTPUT_INVALID
        assert error.value.details == [{"model": MODEL_NAME}]
        assert len(sent_requests) == LLM_MAX_OUTPUT_ATTEMPTS

    @pytest.mark.asyncio
    async def test_complete_structured_keeps_the_answer_out_of_the_logs(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        def answer(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, json=build_chat_completion('{"label": "private answer text"}')
            )

        with pytest.raises(AppException):
            await build_llm_client(answer).complete_structured(
                FakeVerdictModel, MODEL_NAME, build_llm_messages()
            )

        assert "private answer text" not in capsys.readouterr().err

    @pytest.mark.asyncio
    async def test_complete_raises_llm_output_invalid_when_the_answer_has_no_text(
        self,
    ) -> None:
        with pytest.raises(AppException) as error:
            await build_llm_client(
                lambda request: httpx.Response(200, json=build_chat_completion(None))
            ).complete(MODEL_NAME, build_llm_messages())

        assert error.value.error_code == AppErrorCode.LLM_OUTPUT_INVALID

    @pytest.mark.asyncio
    async def test_complete_raises_llm_output_invalid_when_answer_is_not_a_completion(
        self,
    ) -> None:
        with pytest.raises(AppException) as error:
            await build_llm_client(
                lambda request: httpx.Response(200, json={"choices": []})
            ).complete(MODEL_NAME, build_llm_messages())

        assert error.value.error_code == AppErrorCode.LLM_OUTPUT_INVALID

    @pytest.mark.asyncio
    async def test_complete_raises_external_service_unreachable_when_server_is_down(
        self,
    ) -> None:
        def answer(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused")

        with pytest.raises(AppException) as error:
            await build_llm_client(answer).complete(MODEL_NAME, build_llm_messages())

        assert error.value.error_code == AppErrorCode.EXTERNAL_SERVICE_UNREACHABLE

    @pytest.mark.asyncio
    async def test_complete_traces_the_call_with_its_tokens(
        self, tmp_path: Path
    ) -> None:
        trace_path = tmp_path / "trace.jsonl"

        def answer(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    **build_chat_completion("Supported."),
                    "usage": {"prompt_tokens": 42, "completion_tokens": 3},
                },
            )

        trace_recorder = TraceRecorder(trace_path)
        await build_llm_client(answer, trace_recorder=trace_recorder).complete(
            MODEL_NAME, build_llm_messages()
        )
        trace_recorder.close()

        (span,) = [
            SpanModel.model_validate_json(line)
            for line in trace_path.read_text().splitlines()
        ]
        assert (span.kind, span.name, span.status) == (
            SpanKind.LLM,
            MODEL_NAME,
            SpanStatus.OK,
        )
        assert (span.prompt_tokens, span.completion_tokens) == (42, 3)

    @pytest.mark.asyncio
    async def test_complete_traces_a_failed_call_with_its_error_code(
        self, tmp_path: Path
    ) -> None:
        trace_path = tmp_path / "trace.jsonl"

        def answer(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=build_chat_completion(None))

        trace_recorder = TraceRecorder(trace_path)
        with pytest.raises(AppException):
            await build_llm_client(answer, trace_recorder=trace_recorder).complete(
                MODEL_NAME, build_llm_messages()
            )
        trace_recorder.close()

        span = SpanModel.model_validate_json(trace_path.read_text())
        assert (span.status, span.error_code) == (
            SpanStatus.ERROR,
            "LLM_OUTPUT_INVALID",
        )

    @pytest.mark.asyncio
    async def test_list_models_returns_the_model_names(self) -> None:
        sent_requests: list[httpx.Request] = []

        def answer(request: httpx.Request) -> httpx.Response:
            sent_requests.append(request)
            return httpx.Response(
                200,
                json={"object": "list", "data": [{"id": "qwen3:8b"}, {"id": "x"}]},
            )

        models = await build_llm_client(answer).list_models()

        assert models == ["qwen3:8b", "x"]
        assert str(sent_requests[0].url) == "http://models.test/v1/models"
        assert sent_requests[0].method == "GET"

    @pytest.mark.asyncio
    async def test_list_models_raises_when_the_answer_is_not_a_model_list(
        self,
    ) -> None:
        def answer(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"models": "?"})

        with pytest.raises(AppException) as error:
            await build_llm_client(answer).list_models()

        assert error.value.error_code == AppErrorCode.EXTERNAL_REQUEST_FAILED

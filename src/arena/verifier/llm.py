"""How the verifier talks to a model: a chat backend over main's LlmClient,
MockBackend and FaultyBackend for tests, and StructuredModel, which asks for JSON,
validates it and retries with the error.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from typing import Generic, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.llm_client import LlmClient
from arena.models.llm import LlmMessageModel, LlmMessageRole

Message = dict[str, str]
T = TypeVar("T", bound=BaseModel)


class ChatBackend(Protocol):
    """Anything that can answer a chat: a real model server or a test fake."""

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.0,
        json_schema: dict | None = None,
        think: bool | None = None,
    ) -> str:
        """think: False = no reasoning trace, True = reasoning on, None = the
        server's default."""
        ...


class LlmClientBackend:
    """A chat backend over main's LlmClient: one model on the model server (Ollama or
    LM Studio, set by LLM__BASE_URL)."""

    def __init__(self, llm_client: LlmClient, model_name: str):
        self.llm_client, self.model_name = llm_client, model_name

    async def complete(
        self, messages, *, temperature=0.0, json_schema=None, think=None
    ) -> str:
        # json_schema isn't sent: Ollama's schema-constrained mode made Qwen3 run away
        # (empty answers until the token limit), so the prompt asks for the JSON and
        # StructuredModel validates it.
        llm_messages = [
            LlmMessageModel(role=LlmMessageRole(m["role"]), content=m["content"])
            for m in messages
        ]
        return await self.llm_client.complete(
            self.model_name,
            llm_messages,
            temperature=temperature,
            # Ollama ignores Qwen3's "/no_think" and keeps thinking (into a hidden
            # "reasoning" field) unless reasoning_effort is "none" (Ollama 0.40.22)
            reasoning_effort="none" if think is False else None,
        )


class MockBackend:
    """Fixed answers, in order (or a function of the messages). Records every call."""

    def __init__(self, responses: Sequence[str] | Callable[[Sequence[Message]], str]):
        self._responses = responses if callable(responses) else list(responses)
        self.calls: list[list[Message]] = []
        self.options: list[dict] = []  # temperature and think, per call

    async def complete(
        self, messages, *, temperature=0.0, json_schema=None, think=None
    ) -> str:
        self.calls.append(list(messages))
        self.options.append({"temperature": temperature, "think": think})
        if callable(self._responses):
            return self._responses(messages)
        if not self._responses:
            raise RuntimeError("MockBackend ran out of responses")
        return self._responses.pop(0)


class FaultyBackend:
    """Fails the way LlmClient does, for the first `failures` calls, then answers with
    `then`. MODES are failures the verifier rides out; bad_model, a wrong model name,
    is a mistake in the settings and must stay loud."""

    MODES = ("bad_json", "wrong_schema", "timeout", "unreachable", "empty", "no_text")
    LOUD_MODES = ("bad_model",)

    def __init__(self, mode: str, failures: int = 10**9, then: str | None = None):
        if mode not in self.MODES + self.LOUD_MODES:
            raise ValueError(f"mode must be one of {self.MODES + self.LOUD_MODES}")
        self.mode, self.failures, self.then = mode, failures, then
        self.calls = 0

    async def complete(
        self, messages, *, temperature=0.0, json_schema=None, think=None
    ) -> str:
        self.calls += 1
        if self.calls > self.failures and self.then is not None:
            return self.then
        if self.mode == "timeout":  # read timeouts, after the HTTP client's retries
            raise AppException(AppErrorCode.EXTERNAL_REQUEST_FAILED)
        if self.mode == "unreachable":
            raise AppException(AppErrorCode.EXTERNAL_SERVICE_UNREACHABLE)
        if self.mode == "no_text":  # the server answered, but with no text
            raise AppException(AppErrorCode.LLM_OUTPUT_INVALID)
        if self.mode == "bad_model":  # Ollama answers 404 for a model it doesn't have
            raise AppException(
                AppErrorCode.EXTERNAL_REQUEST_FAILED, details=[{"status_code": 404}]
            )
        return {
            "bad_json": '{"claims": [ {"text": "unterminated',
            "wrong_schema": '{"items": 42}',
            "empty": "",
        }[self.mode]


class StructuredOutputError(RuntimeError):
    """The model gave no valid answer after all its tries."""


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str) -> str:
    """Strip Qwen3 <think> blocks and markdown fences; return the outermost JSON
    object."""
    text = _THINK.sub("", text).strip()
    fenced = _FENCE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found")
    return text[start : end + 1]


def rides_out(error: AppException) -> bool:
    """Whether the verifier carries on without the model (the extractor falls back to
    the regex baseline, the agent says unverifiable) rather than stopping: the model
    server is down, timed out or failed on its side, or gave an unusable answer. A 4xx
    answer (a wrong model name) or a refused key is a mistake in the settings, and
    should be seen."""
    if error.error_code in (
        AppErrorCode.EXTERNAL_SERVICE_UNREACHABLE,
        AppErrorCode.LLM_OUTPUT_INVALID,
    ):
        return True
    if error.error_code is AppErrorCode.EXTERNAL_REQUEST_FAILED:
        statuses = [d.get("status_code") for d in error.details or []]
        return not any(isinstance(s, int) and 400 <= s < 500 for s in statuses)
    return False


class StructuredModel(Generic[T]):
    """Asks for JSON matching `schema`, validates it, and retries with the error on
    failure. Never hands raw model text to the caller."""

    def __init__(
        self,
        backend: ChatBackend,
        schema: type[T],
        max_retries: int = 2,
        send_schema: bool = True,
    ):
        self.backend, self.schema = backend, schema
        self.max_retries, self.send_schema = max_retries, send_schema

    async def generate(
        self,
        messages: Sequence[Message],
        temperature: float = 0.0,
        think: bool | None = None,
    ) -> T:
        msgs = list(messages)
        js = self.schema.model_json_schema() if self.send_schema else None
        last_err: Exception | None = None
        tries = 0
        for _ in range(self.max_retries + 1):
            tries += 1
            try:
                raw = await self.backend.complete(
                    msgs, temperature=temperature, json_schema=js, think=think
                )
            except AppException as e:
                if not rides_out(e):
                    raise
                last_err = e
                if e.error_code is AppErrorCode.LLM_OUTPUT_INVALID:
                    continue  # no text: asking again may get one
                break  # the server is down or keeps failing: it was already retried
            try:
                return self.schema.model_validate(json.loads(extract_json(raw)))
            except (
                ValueError,
                ValidationError,
            ) as e:  # JSONDecodeError is a ValueError
                last_err = e
                msgs = [
                    *msgs,
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": f"Your answer was not valid JSON for the schema: "
                        f"{str(e)[:300]}. "
                        "Reply again with only the JSON object.",
                    },
                ]
        raise StructuredOutputError(
            f"{self.schema.__name__}: no valid output after {tries} "
            f"{'try' if tries == 1 else 'tries'}: {last_err}"
        )

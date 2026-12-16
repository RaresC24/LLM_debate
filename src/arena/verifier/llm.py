"""How the verifier talks to a model: a chat backend, MockBackend and FaultyBackend
for tests, and StructuredModel, which asks for JSON, validates it and retries with
the error.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Sequence
from importlib import import_module
from typing import Generic, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

Message = dict[str, str]
T = TypeVar("T", bound=BaseModel)

DEFAULT_SERVER = (
    "http://localhost:11434/v1"  # Ollama; LM Studio is http://localhost:1234/v1
)


class ChatBackend(Protocol):
    """Anything that can answer a chat: a real model server or a test fake."""

    def complete(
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


class OpenAIBackend:
    """Talks to any OpenAI-compatible server. Ollama or LM Studio is only a URL
    change."""

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        timeout: float = 120.0,
        max_tokens: int = 1024,
        use_schema: bool = False,
    ):
        # use_schema=False: Ollama's schema-constrained mode made Qwen3 run away (empty
        # answers until max_tokens). Prompt + validation + retry is more reliable. the
        # openai package isn't one of main's dependencies: install it to use this
        openai = import_module("openai")

        self.model, self.max_tokens, self.use_schema = model, max_tokens, use_schema
        self.client = openai.OpenAI(
            base_url=base_url or os.getenv("ARENA_MODEL_SERVER", DEFAULT_SERVER),
            api_key=os.getenv("ARENA_MODEL_API_KEY", "not-needed"),
            timeout=timeout,
            max_retries=0,  # StructuredModel does the retrying
        )

    def complete(
        self, messages, *, temperature=0.0, json_schema=None, think=None
    ) -> str:
        openai = import_module("openai")
        kwargs = {}
        if think is False:
            # Ollama ignores Qwen3's "/no_think" and keeps thinking (into a hidden
            # "reasoning" field) unless reasoning_effort is "none". Tested on Ollama
            # 0.40.22.
            kwargs["reasoning_effort"] = "none"
        if json_schema is not None and self.use_schema:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": json_schema},
            }
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=list(messages),
                temperature=temperature,
                max_tokens=self.max_tokens,
                **kwargs,
            )
        except (
            openai.APITimeoutError
        ) as e:  # not a subclass of the built-in TimeoutError
            raise TimeoutError(str(e)) from e
        except openai.APIConnectionError as e:
            raise ConnectionError(f"model server unreachable: {e}") from e
        return resp.choices[0].message.content or ""


class MockBackend:
    """Fixed answers, in order (or a function of the messages). Records every call."""

    def __init__(self, responses: Sequence[str] | Callable[[Sequence[Message]], str]):
        self._responses = responses if callable(responses) else list(responses)
        self.calls: list[list[Message]] = []
        self.options: list[dict] = []  # temperature and think, per call

    def complete(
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
    """Fails in a chosen way for the first `failures` calls, then answers with
    `then`."""

    MODES = ("bad_json", "wrong_schema", "timeout", "unreachable", "empty")

    def __init__(self, mode: str, failures: int = 10**9, then: str | None = None):
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        self.mode, self.failures, self.then = mode, failures, then
        self.calls = 0

    def complete(
        self, messages, *, temperature=0.0, json_schema=None, think=None
    ) -> str:
        self.calls += 1
        if self.calls > self.failures and self.then is not None:
            return self.then
        if self.mode == "timeout":
            raise TimeoutError("FaultyBackend: simulated timeout")
        if self.mode == "unreachable":
            raise ConnectionError("FaultyBackend: simulated unreachable server")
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

    def generate(
        self,
        messages: Sequence[Message],
        temperature: float = 0.0,
        think: bool | None = None,
    ) -> T:
        msgs = list(messages)
        js = self.schema.model_json_schema() if self.send_schema else None
        last_err: Exception | None = None
        for _ in range(self.max_retries + 1):
            try:
                raw = self.backend.complete(
                    msgs, temperature=temperature, json_schema=js, think=think
                )
            except (TimeoutError, ConnectionError) as e:
                last_err = e
                continue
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
            f"{self.schema.__name__}: no valid output after {self.max_retries + 1} "
            f"tries: {last_err}"
        )

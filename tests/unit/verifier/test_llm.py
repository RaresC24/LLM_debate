import pytest
from pydantic import BaseModel

from arena.verifier.llm import (
    FaultyBackend,
    MockBackend,
    OpenAIBackend,
    StructuredModel,
    StructuredOutputError,
    extract_json,
)


class Answer(BaseModel):
    value: int


def test_extract_json_strips_think_block_and_fence():
    raw = '<think>hmm</think>\nSure:\n```json\n{"value": 1}\n```'
    assert extract_json(raw) == '{"value": 1}'


def test_extract_json_without_object():
    with pytest.raises(ValueError):
        extract_json("sorry, I can't do that")


def test_structured_model_shows_the_error_and_retries():
    backend = MockBackend(['{"value": "x"}', '{"value": 2}'])
    assert (
        StructuredModel(backend, Answer)
        .generate([{"role": "user", "content": "hi"}])
        .value
        == 2
    )
    assert [m["role"] for m in backend.calls[1]] == ["user", "assistant", "user"]
    assert "not valid JSON" in backend.calls[1][-1]["content"]


@pytest.mark.parametrize("mode", FaultyBackend.MODES)
def test_structured_model_gives_up_after_three_tries(mode):
    backend = FaultyBackend(mode)
    with pytest.raises(StructuredOutputError):
        StructuredModel(backend, Answer).generate([{"role": "user", "content": "hi"}])
    assert backend.calls == 3


def test_openai_backend_turns_sdk_timeout_into_builtin_timeout():
    openai = pytest.importorskip("openai")

    class Completions:
        def create(self, **kw):
            err = openai.APITimeoutError.__new__(openai.APITimeoutError)
            Exception.__init__(err, "Request timed out.")
            raise err

    backend = OpenAIBackend("qwen3:8b")
    backend.client = type(
        "Client", (), {"chat": type("Chat", (), {"completions": Completions()})}
    )
    with pytest.raises(TimeoutError):
        backend.complete([{"role": "user", "content": "hi"}])


@pytest.mark.parametrize(
    "think, sent", [(False, {"reasoning_effort": "none"}), (True, {}), (None, {})]
)
def test_openai_backend_turns_thinking_off_through_the_api(think, sent):
    pytest.importorskip("openai")
    seen = {}

    class Completions:
        def create(self, **kw):
            seen.update(kw)
            msg = type("M", (), {"content": "ok"})
            return type("R", (), {"choices": [type("C", (), {"message": msg})]})

    backend = OpenAIBackend("qwen3:8b")
    backend.client = type(
        "Client", (), {"chat": type("Chat", (), {"completions": Completions()})}
    )
    backend.complete([{"role": "user", "content": "hi"}], think=think)
    assert {k: v for k, v in seen.items() if k == "reasoning_effort"} == sent


def test_structured_model_passes_think_to_the_backend():
    backend = MockBackend(['{"value": 1}'])
    StructuredModel(backend, Answer).generate(
        [{"role": "user", "content": "hi"}], think=False
    )
    assert backend.options == [{"temperature": 0.0, "think": False}]

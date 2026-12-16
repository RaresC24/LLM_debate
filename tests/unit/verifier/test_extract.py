import json

import pytest

from arena.verifier import LLMClaimExtractor, RegexClaimExtractor
from arena.verifier.llm import FaultyBackend, MockBackend, StructuredOutputError
from arena.verifier.models import ClaimKind, Side, Turn

TEXT = (
    "France gets 70% of its electricity from nuclear, and its emissions per kWh are 10 "
    "times "
    "lower than Germany's. Any serious country should follow that example."
)


def turn(text: str = TEXT) -> Turn:
    return Turn(
        debate_id="d1", turn_id="t3", speaker="A", side=Side.PRO, round=2, text=text
    )


def c(
    text: str, kind: str = "factual", priority: int = 1, source: str | None = None
) -> dict:
    return {"text": text, "kind": kind, "priority": priority, "named_source": source}


def answer(*claims: dict) -> str:
    return json.dumps({"claims": list(claims)})


GOOD = answer(
    c("France gets 70% of its electricity from nuclear power."),
    c("France's emissions per kWh are 10 times lower than Germany's."),
    c("Serious countries should follow France's example.", "opinion", 3),
)


def test_extracts_claims_and_drops_opinions():
    claims = LLMClaimExtractor(MockBackend([GOOD])).extract(turn())
    assert [x.text for x in claims] == [
        "France gets 70% of its electricity from nuclear power.",
        "France's emissions per kWh are 10 times lower than Germany's.",
    ]
    assert [x.claim_id for x in claims] == ["t3-c1", "t3-c2"]
    assert all(x.kind is ClaimKind.FACTUAL and x.priority == 1 for x in claims)


def test_the_models_order_is_not_trusted():
    out = answer(
        c("By 2040 nuclear will be the cheapest source.", "prediction", 1),
        c("France gets 70% of its electricity from nuclear power.", priority=2),
    )
    claims = LLMClaimExtractor(MockBackend([out])).extract(
        turn(
            "France gets 70% of its electricity from nuclear. By 2040 nuclear will be "
            "the "
            "cheapest source."
        )
    )
    assert [x.kind for x in claims] == [ClaimKind.FACTUAL, ClaimKind.PREDICTION]
    assert [x.priority for x in claims] == [1, 3]


def test_prompt_contains_the_turn_and_the_no_think_switch():
    backend = MockBackend([GOOD])
    LLMClaimExtractor(backend).extract(turn())
    system, user = backend.calls[0]
    assert system["role"] == "system" and "claim extractor" in system["content"]
    assert user["content"] == f'Turn (PRO): "{TEXT}"\n/no_think'

    backend = MockBackend([GOOD])
    LLMClaimExtractor(backend, think=True).extract(turn())
    assert "/no_think" not in backend.calls[0][1]["content"]


def test_empty_turn_makes_no_model_call():
    backend = MockBackend([])
    assert LLMClaimExtractor(backend).extract(turn("   ")) == []
    assert backend.calls == []


def test_handles_think_block_and_markdown_fence():
    raw = f"<think>let me see</think>\nHere you go:\n```json\n{GOOD}\n```"
    assert len(LLMClaimExtractor(MockBackend([raw])).extract(turn())) == 2


def test_retries_after_bad_json_and_shows_the_model_its_error():
    bad = answer(
        c("France gets 70% of its electricity from nuclear power.", kind="fact")
    )
    backend = MockBackend([bad, GOOD])
    assert len(LLMClaimExtractor(backend).extract(turn())) == 2
    retry = backend.calls[1]
    assert [m["role"] for m in retry] == ["system", "user", "assistant", "user"]
    assert "not valid JSON" in retry[-1]["content"] and "kind" in retry[-1]["content"]


def test_retries_after_a_timeout():
    backend = FaultyBackend("timeout", failures=2, then=GOOD)
    assert len(LLMClaimExtractor(backend).extract(turn())) == 2
    assert backend.calls == 3


def test_without_a_fallback_a_broken_model_raises():
    with pytest.raises(StructuredOutputError):
        LLMClaimExtractor(FaultyBackend("wrong_schema")).extract(turn())


def test_more_than_eight_claims_is_rejected():
    nine = answer(*[c("France gets 70% of its electricity from nuclear power.")] * 9)
    with pytest.raises(StructuredOutputError):
        LLMClaimExtractor(MockBackend([nine] * 3)).extract(turn())


@pytest.mark.parametrize("mode", FaultyBackend.MODES)
def test_falls_back_to_the_baseline_when_the_model_keeps_failing(mode):
    ex = LLMClaimExtractor(FaultyBackend(mode), fallback=RegexClaimExtractor())
    claims = ex.extract(turn())
    assert ex.used_fallback
    assert [x.text for x in claims] == [
        (
            "France gets 70% of its electricity from nuclear, and its emissions per "
            "kWh are 10 "
            "times lower than Germany's."
        )
    ]


def test_used_fallback_resets_on_the_next_turn():
    ex = LLMClaimExtractor(
        FaultyBackend("timeout", failures=3, then=GOOD), fallback=RegexClaimExtractor()
    )
    ex.extract(turn())
    assert ex.used_fallback
    ex.extract(turn())
    assert not ex.used_fallback


def test_invented_claims_are_dropped():
    # what qwen3 once answered for this kind of turn under Ollama's JSON-schema mode
    out = answer(
        c("France gets 70% of its electricity from nuclear power."),
        c(
            "The company has a strong reputation for quality and reliability.",
            priority=2,
        ),
        c("France gets 85% of its electricity from nuclear power."),
    )
    claims = LLMClaimExtractor(MockBackend([out])).extract(turn())
    assert [x.text for x in claims] == [
        "France gets 70% of its electricity from nuclear power."
    ]


def test_cli_with_the_baseline(capsys):
    from arena.verifier.__main__ import main

    text = "France gets 70% of its electricity from nuclear. We should copy them."
    main(["extract", "--baseline", text])
    lines = capsys.readouterr().out.splitlines()
    assert (
        json.loads(lines[0])["text"]
        == "France gets 70% of its electricity from nuclear."
    )
    assert lines[-1].startswith("-- 1 claims in")


@pytest.mark.parametrize("think", [False, True])
def test_the_thinking_toggle_reaches_the_backend(think):
    backend = MockBackend([GOOD])
    LLMClaimExtractor(backend, think=think).extract(turn())
    assert backend.options == [{"temperature": 0.0, "think": think}]

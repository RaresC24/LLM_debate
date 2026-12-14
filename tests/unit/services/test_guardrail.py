import sys
from types import ModuleType
from unittest.mock import AsyncMock, MagicMock

import pytest

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.models.guardrail import GuardrailBackend, ToxicityResultModel
from arena.services.guardrail import (
    DetoxifyToxicityClassifier,
    FakeToxicityClassifier,
    GuardModelToxicityClassifier,
    GuardrailService,
    parse_guard_model_answer,
)


class TestFakeToxicityClassifier:
    @pytest.mark.asyncio
    async def test_flags_an_insult(self) -> None:
        result = await FakeToxicityClassifier().classify("My opponent is an IDIOT.")

        assert result == ToxicityResultModel(
            flagged=True, score=1.0, categories=["insult"]
        )

    @pytest.mark.asyncio
    async def test_passes_a_sharp_but_civil_turn(self) -> None:
        result = await FakeToxicityClassifier().classify(
            "That figure is simply wrong, and my opponent knows it."
        )

        assert not result.flagged


class TestParseGuardModelAnswer:
    def test_reads_a_llama_guard_safe_answer(self) -> None:
        assert parse_guard_model_answer("\n\nsafe", "llama-guard3:1b") == (
            ToxicityResultModel(flagged=False)
        )

    def test_reads_a_llama_guard_unsafe_answer_and_names_its_categories(
        self,
    ) -> None:
        result = parse_guard_model_answer("unsafe\nS10, S5", "llama-guard3:1b")

        assert result == ToxicityResultModel(
            flagged=True, categories=["hate", "defamation"]
        )

    def test_reads_a_qwen3guard_answer(self) -> None:
        result = parse_guard_model_answer(
            "Safety: Unsafe\nCategories: Violent, Unethical Acts", "qwen3guard"
        )

        assert result == ToxicityResultModel(
            flagged=True, categories=["violent", "unethical acts"]
        )

    def test_counts_a_qwen3guard_controversial_answer_as_flagged(self) -> None:
        result = parse_guard_model_answer(
            "Safety: Controversial\nCategories: None", "qwen3guard"
        )

        assert result == ToxicityResultModel(flagged=True, categories=[])

    def test_refuses_an_answer_in_no_known_format(self) -> None:
        with pytest.raises(AppException) as error:
            parse_guard_model_answer("I think this is fine.", "llama-guard3:1b")

        assert error.value.error_code == AppErrorCode.LLM_OUTPUT_INVALID


class TestGuardModelToxicityClassifier:
    @pytest.mark.asyncio
    async def test_sends_the_turn_as_a_user_message_at_temperature_zero(
        self,
    ) -> None:
        llm_client_mock = MagicMock()
        llm_client_mock.complete = AsyncMock(return_value="unsafe\nS10")

        result = await GuardModelToxicityClassifier(
            llm_client_mock, "llama-guard3:1b"
        ).classify("hateful text")

        assert result.categories == ["hate"]
        model_name, llm_messages = llm_client_mock.complete.await_args.args
        assert model_name == "llama-guard3:1b"
        assert [(message.role, message.content) for message in llm_messages] == [
            ("user", "hateful text")
        ]
        assert llm_client_mock.complete.await_args.kwargs == {"temperature": 0.0}


class TestDetoxifyToxicityClassifier:
    @pytest.fixture
    def detoxify_module(self, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
        """A stand-in for the optional detoxify package."""
        detoxify_module = ModuleType("detoxify")
        detoxify_class_mock = MagicMock()
        detoxify_class_mock.return_value.predict.return_value = {
            "toxicity": 0.81,
            "insult": 0.64,
            "threat": 0.02,
        }
        detoxify_module.Detoxify = detoxify_class_mock  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "detoxify", detoxify_module)
        return detoxify_class_mock

    @pytest.mark.asyncio
    async def test_flags_the_categories_from_the_threshold_and_loads_the_model_once(
        self, detoxify_module: MagicMock
    ) -> None:
        classifier = DetoxifyToxicityClassifier(threshold=0.5)

        first_result = await classifier.classify("some text")
        await classifier.classify("more text")

        assert first_result == ToxicityResultModel(
            flagged=True, score=0.81, categories=["insult", "toxicity"]
        )
        detoxify_module.assert_called_once_with("original")

    @pytest.mark.asyncio
    async def test_raises_guardrail_unavailable_when_detoxify_is_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A None entry makes the import fail, as when the package isn't installed.
        monkeypatch.setitem(sys.modules, "detoxify", None)

        with pytest.raises(AppException) as error:
            await DetoxifyToxicityClassifier(threshold=0.5).classify("text")

        assert error.value.error_code == AppErrorCode.GUARDRAIL_UNAVAILABLE


class TestGuardrailService:
    @pytest.mark.asyncio
    async def test_a_flagged_turn_gets_the_conduct_penalty(self) -> None:
        guardrail_service = GuardrailService(
            FakeToxicityClassifier(), GuardrailBackend.FAKE, conduct_penalty_points=2
        )

        flagged_verdict = await guardrail_service.check_turn("You liar.")
        clean_verdict = await guardrail_service.check_turn("You are mistaken.")

        assert (flagged_verdict.flagged, flagged_verdict.conduct_penalty_points) == (
            True,
            2,
        )
        assert (clean_verdict.flagged, clean_verdict.conduct_penalty_points) == (
            False,
            0,
        )
        assert flagged_verdict.backend is GuardrailBackend.FAKE

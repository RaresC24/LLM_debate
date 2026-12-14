from collections.abc import Iterator
from contextlib import ExitStack
from functools import partial
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from arena.app_context import AppContext
from arena.config.settings import AppSettings, GuardrailSettings, TelemetrySettings
from arena.models.guardrail import GuardrailBackend
from arena.services.access_policy import AccessPolicy
from arena.services.audit_log import AuditLogService
from arena.services.debate_tools import DebateToolBackends
from arena.services.health import HealthService
from arena.services.ledger import LedgerService
from arena.services.write_token import WriteTokenService

APP_CONTEXT_MODULE = "arena.app_context"
CLOSED_CLASS_NAMES = ("Database", "VectorStore", "HttpClient")


class TestAppContext:
    @pytest.fixture
    def closed_class_names(self) -> list[str]:
        return []

    @pytest.fixture
    def class_mocks(
        self, closed_class_names: list[str]
    ) -> Iterator[dict[str, MagicMock]]:
        with ExitStack() as exit_stack:
            exit_stack.enter_context(patch(f"{APP_CONTEXT_MODULE}.LlmClient"))
            class_mocks = {
                class_name: exit_stack.enter_context(
                    patch(f"{APP_CONTEXT_MODULE}.{class_name}")
                )
                for class_name in CLOSED_CLASS_NAMES
            }
            for class_name, class_mock in class_mocks.items():
                class_mock.return_value.close = AsyncMock(
                    side_effect=partial(closed_class_names.append, class_name)
                )
            yield class_mocks

    @pytest.mark.asyncio
    async def test_open_closes_the_objects_in_reverse_order(
        self, class_mocks: dict[str, MagicMock], closed_class_names: list[str]
    ) -> None:
        async with AppContext.open(AppSettings()):
            assert closed_class_names == []

        assert closed_class_names == ["HttpClient", "VectorStore", "Database"]

    @pytest.mark.asyncio
    async def test_open_closes_what_exists_when_a_build_fails(
        self, class_mocks: dict[str, MagicMock], closed_class_names: list[str]
    ) -> None:
        class_mocks["HttpClient"].side_effect = OSError("startup failed")

        with pytest.raises(OSError):
            async with AppContext.open(AppSettings()):
                pass

        assert closed_class_names == ["VectorStore", "Database"]

    @pytest.mark.asyncio
    async def test_build_health_service_returns_a_health_service(
        self, class_mocks: dict[str, MagicMock]
    ) -> None:
        async with AppContext.open(AppSettings()) as app_context:
            assert isinstance(app_context.build_health_service(), HealthService)

    @pytest.mark.asyncio
    async def test_open_builds_the_debate_tool_backends(
        self, class_mocks: dict[str, MagicMock]
    ) -> None:
        async with AppContext.open(AppSettings()) as app_context:
            assert isinstance(app_context.debate_tool_backends, DebateToolBackends)

    @pytest.mark.asyncio
    async def test_build_ledger_service_returns_a_ledger_service(
        self, class_mocks: dict[str, MagicMock]
    ) -> None:
        async with AppContext.open(AppSettings()) as app_context:
            assert isinstance(app_context.build_ledger_service(), LedgerService)

    @pytest.mark.asyncio
    async def test_build_policy_services_return_their_services(
        self, class_mocks: dict[str, MagicMock]
    ) -> None:
        async with AppContext.open(AppSettings()) as app_context:
            assert isinstance(app_context.build_access_policy(), AccessPolicy)
            assert isinstance(
                app_context.build_write_token_service(), WriteTokenService
            )
            assert isinstance(app_context.build_audit_log_service(), AuditLogService)

    @pytest.mark.parametrize(
        ("backend", "classifier_class_name"),
        [
            (GuardrailBackend.FAKE, "FakeToxicityClassifier"),
            (GuardrailBackend.DETOXIFY, "DetoxifyToxicityClassifier"),
            (GuardrailBackend.GUARD_MODEL, "GuardModelToxicityClassifier"),
        ],
    )
    @pytest.mark.asyncio
    async def test_build_guardrail_service_uses_the_configured_classifier(
        self,
        class_mocks: dict[str, MagicMock],
        backend: GuardrailBackend,
        classifier_class_name: str,
    ) -> None:
        app_settings = AppSettings(guardrail=GuardrailSettings(backend=backend))

        async with AppContext.open(app_settings) as app_context:
            guardrail_service = app_context.build_guardrail_service()

        classifier = guardrail_service._toxicity_classifier
        assert type(classifier).__name__ == classifier_class_name

    @pytest.mark.asyncio
    async def test_open_traces_to_one_file_per_process_when_enabled(
        self, class_mocks: dict[str, MagicMock]
    ) -> None:
        app_settings = AppSettings(
            telemetry=TelemetrySettings(enabled=True, trace_directory="runs/x")
        )

        async with AppContext.open(app_settings) as app_context:
            trace_path = app_context.trace_recorder.trace_path

        assert trace_path is not None
        assert trace_path.parent.as_posix() == "runs/x"
        assert trace_path.name.startswith("trace-")
        assert trace_path.suffix == ".jsonl"

    @pytest.mark.asyncio
    async def test_open_traces_nothing_when_disabled(
        self, class_mocks: dict[str, MagicMock]
    ) -> None:
        app_settings = AppSettings(telemetry=TelemetrySettings(enabled=False))

        async with AppContext.open(app_settings) as app_context:
            assert app_context.trace_recorder.trace_path is None

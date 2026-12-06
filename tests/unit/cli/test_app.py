from collections.abc import Iterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from arena.cli.app import CLI_FAILURE_EXIT_CODE, CLI_SUCCESS_EXIT_CODE, CommandLineApp
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.request_context import RequestContext

APP_CONTEXT_PATH = "arena.cli.app.AppContext"
SETUP_LOGGING_PATH = "arena.cli.app.setup_logging"
HEALTH_COMMAND_EXECUTE_PATH = "arena.cli.health.HealthCommand.execute"


class TestCommandLineApp:
    @pytest.fixture(autouse=True)
    def setup_logging_mock(self) -> Iterator[MagicMock]:
        with patch(SETUP_LOGGING_PATH) as setup_logging_mock:
            yield setup_logging_mock

    @pytest.fixture
    def app_context_class_mock(self) -> Iterator[MagicMock]:
        with patch(APP_CONTEXT_PATH) as app_context_class_mock:
            yield app_context_class_mock

    @pytest.fixture
    def execute_mock(self, app_context_class_mock: MagicMock) -> Iterator[AsyncMock]:
        with patch(HEALTH_COMMAND_EXECUTE_PATH, new_callable=AsyncMock) as execute_mock:
            yield execute_mock

    def test_run_command_returns_success_and_runs_under_a_trace_id(
        self, app_context_class_mock: MagicMock, execute_mock: AsyncMock
    ) -> None:
        trace_ids: list[str | None] = []
        execute_mock.side_effect = lambda app_context, arguments: trace_ids.append(
            RequestContext.get_trace_id()
        )

        exit_code = CommandLineApp().run_command(["health"])

        assert exit_code == CLI_SUCCESS_EXIT_CODE
        app_context_class_mock.open.assert_called_once()
        assert trace_ids[0] is not None
        assert RequestContext.get_trace_id() is None

    def test_run_command_returns_failure_when_the_command_raises(
        self, execute_mock: AsyncMock
    ) -> None:
        execute_mock.side_effect = AppException(AppErrorCode.DATABASE_UNAVAILABLE)

        exit_code = CommandLineApp().run_command(["health"])

        assert exit_code == CLI_FAILURE_EXIT_CODE

    def test_run_command_returns_failure_when_the_command_crashes(
        self, execute_mock: AsyncMock
    ) -> None:
        execute_mock.side_effect = RuntimeError("boom")

        exit_code = CommandLineApp().run_command(["health"])

        assert exit_code == CLI_FAILURE_EXIT_CODE

    def test_run_command_exits_when_the_command_is_unknown(self) -> None:
        with pytest.raises(SystemExit):
            CommandLineApp().run_command(["unknown-command"])

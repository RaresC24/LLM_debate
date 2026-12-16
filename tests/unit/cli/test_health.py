from argparse import Namespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from arena.cli.health import HealthCommand
from arena.models.health import HealthResponseModel, ModelServerHealthModel


class TestHealthCommand:
    @pytest.mark.asyncio
    async def test_execute_checks_the_health(self) -> None:
        health_service_mock = AsyncMock()
        health_service_mock.check_health.return_value = HealthResponseModel(
            name="arena-test", version="1.2.3"
        )
        health_service_mock.check_model_server.return_value = ModelServerHealthModel(
            base_url="http://models.test/v1", models=["qwen3:8b"]
        )
        app_context_mock = MagicMock()
        app_context_mock.build_health_service.return_value = health_service_mock

        await HealthCommand().execute(app_context_mock, Namespace())

        health_service_mock.check_health.assert_awaited_once()
        health_service_mock.check_model_server.assert_awaited_once()

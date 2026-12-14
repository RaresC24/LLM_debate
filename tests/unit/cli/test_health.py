from argparse import Namespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from arena.cli.health import HealthCommand
from arena.models.health import HealthResponseModel


class TestHealthCommand:
    @pytest.mark.asyncio
    async def test_execute_checks_the_health(self) -> None:
        health_service_mock = AsyncMock()
        health_service_mock.check_health.return_value = HealthResponseModel(
            name="arena-test", version="1.2.3"
        )
        app_context_mock = MagicMock()
        app_context_mock.build_health_service.return_value = health_service_mock

        await HealthCommand().execute(app_context_mock, Namespace())

        health_service_mock.check_health.assert_awaited_once()

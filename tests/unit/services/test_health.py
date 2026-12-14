from unittest.mock import AsyncMock

import pytest

from arena.config.settings import AppInfoSettings
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.models.health import HealthResponseModel
from arena.services.health import HealthService


def build_app_info_settings() -> AppInfoSettings:
    return AppInfoSettings(name="arena-test", version="1.2.3")


class TestHealthService:
    @pytest.fixture
    def database_mock(self) -> AsyncMock:
        return AsyncMock()

    @pytest.fixture
    def vector_store_mock(self) -> AsyncMock:
        return AsyncMock()

    @pytest.fixture
    def health_service(
        self, database_mock: AsyncMock, vector_store_mock: AsyncMock
    ) -> HealthService:
        return HealthService(
            build_app_info_settings(), database_mock, vector_store_mock
        )

    @pytest.mark.asyncio
    async def test_check_health_returns_name_and_version_when_both_stores_answer(
        self,
        health_service: HealthService,
        database_mock: AsyncMock,
        vector_store_mock: AsyncMock,
    ) -> None:
        health_response_model = await health_service.check_health()

        assert health_response_model == HealthResponseModel(
            name="arena-test", version="1.2.3"
        )
        database_mock.check_connection.assert_awaited_once()
        vector_store_mock.check_connection.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_check_health_raises_database_unavailable_when_database_is_down(
        self, health_service: HealthService, database_mock: AsyncMock
    ) -> None:
        database_mock.check_connection.side_effect = AppException(
            AppErrorCode.DATABASE_UNAVAILABLE
        )

        with pytest.raises(AppException) as error:
            await health_service.check_health()

        assert error.value.error_code == AppErrorCode.DATABASE_UNAVAILABLE

    @pytest.mark.asyncio
    async def test_check_health_raises_vector_store_unavailable_when_qdrant_is_down(
        self, health_service: HealthService, vector_store_mock: AsyncMock
    ) -> None:
        vector_store_mock.check_connection.side_effect = AppException(
            AppErrorCode.VECTOR_STORE_UNAVAILABLE
        )

        with pytest.raises(AppException) as error:
            await health_service.check_health()

        assert error.value.error_code == AppErrorCode.VECTOR_STORE_UNAVAILABLE

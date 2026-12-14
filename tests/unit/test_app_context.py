from collections.abc import Iterator
from contextlib import ExitStack
from functools import partial
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from arena.app_context import AppContext
from arena.config.settings import AppSettings
from arena.services.health import HealthService
from arena.web.services.page import PageService
from arena.web.services.research import ResearchService
from arena.web.services.search import SearchService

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
    async def test_build_search_service_returns_a_search_service(
        self, class_mocks: dict[str, MagicMock]
    ) -> None:
        async with AppContext.open(AppSettings()) as app_context:
            assert isinstance(app_context.build_search_service(), SearchService)

    @pytest.mark.asyncio
    async def test_build_page_service_returns_a_page_service(
        self, class_mocks: dict[str, MagicMock]
    ) -> None:
        async with AppContext.open(AppSettings()) as app_context:
            assert isinstance(app_context.build_page_service(), PageService)

    @pytest.mark.asyncio
    async def test_build_research_service_returns_a_research_service(
        self, class_mocks: dict[str, MagicMock]
    ) -> None:
        async with AppContext.open(AppSettings()) as app_context:
            assert isinstance(app_context.build_research_service(), ResearchService)

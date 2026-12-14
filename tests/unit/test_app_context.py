from collections.abc import Iterator
from contextlib import ExitStack
from functools import partial
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import SecretStr

from arena.app_context import AppContext
from arena.config.settings import AppSettings, SearchProviderSettings, WebSettings
from arena.debate.services.motion import MotionService
from arena.services.health import HealthService
from arena.web.models.search import SearchProviderName
from arena.web.search_providers.brave_search_provider import BraveSearchProvider
from arena.web.search_providers.duckduckgo_search_provider import (
    DuckDuckGoSearchProvider,
)
from arena.web.search_providers.tavily_search_provider import TavilySearchProvider
from arena.web.search_providers.wikipedia_search_provider import (
    WikipediaSearchProvider,
)
from arena.web.services.fact_check import FactCheckService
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

    @pytest.mark.asyncio
    async def test_build_motion_service_returns_a_motion_service(
        self, class_mocks: dict[str, MagicMock]
    ) -> None:
        async with AppContext.open(AppSettings()) as app_context:
            assert isinstance(app_context.build_motion_service(), MotionService)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fact_check_api_key", [None, SecretStr("fake-key")])
    async def test_build_fact_check_service_has_an_api_client_only_with_a_key(
        self, class_mocks: dict[str, MagicMock], fact_check_api_key: SecretStr | None
    ) -> None:
        app_settings = AppSettings(
            web=WebSettings(fact_check_api_key=fact_check_api_key)
        )

        async with AppContext.open(app_settings) as app_context:
            fact_check_service = app_context.build_fact_check_service()

        assert isinstance(fact_check_service, FactCheckService)
        assert (
            fact_check_service._google_fact_check_client is not None  # pyright: ignore[reportPrivateUsage] -- the wiring is the unit under test
        ) is (fact_check_api_key is not None)

    def test_build_search_providers_adds_the_providers_that_have_a_key(
        self,
    ) -> None:
        provider_settings = SearchProviderSettings(api_key=SecretStr("fake-key"))
        web_settings = WebSettings(
            search_providers={
                SearchProviderName.TAVILY: provider_settings,
                SearchProviderName.BRAVE: provider_settings,
            }
        )

        search_providers = AppContext._build_search_providers(  # pyright: ignore[reportPrivateUsage] -- the wiring is the unit under test
            MagicMock(), web_settings
        )

        assert {
            provider_name: type(search_provider)
            for provider_name, search_provider in search_providers.items()
        } == {
            SearchProviderName.DUCKDUCKGO: DuckDuckGoSearchProvider,
            SearchProviderName.WIKIPEDIA: WikipediaSearchProvider,
            SearchProviderName.TAVILY: TavilySearchProvider,
            SearchProviderName.BRAVE: BraveSearchProvider,
        }

from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Self

from arena.config.logging import get_logger
from arena.config.settings import AppSettings, WebSettings
from arena.database.database import Database
from arena.debate.helper.motion_dataset_reader import MotionDatasetReader
from arena.debate.services.motion import MotionService
from arena.helper.http_client import HttpClient
from arena.helper.json_lines_file_helper import JsonLinesFileHelper
from arena.helper.llm_client import LlmClient
from arena.services.health import HealthService
from arena.vector_store.vector_store import VectorStore
from arena.web.helper.claim_review_parser import ClaimReviewParser
from arena.web.helper.google_fact_check_client import GoogleFactCheckClient
from arena.web.helper.page_extractor import PageExtractor
from arena.web.helper.public_web_client import PublicWebClient
from arena.web.mapper.web_page_mapper import WebPageMapper
from arena.web.mapper.web_search_mapper import WebSearchMapper
from arena.web.models.search import SearchProviderName
from arena.web.search_providers.brave_search_provider import BraveSearchProvider
from arena.web.search_providers.duckduckgo_search_provider import (
    DuckDuckGoSearchProvider,
)
from arena.web.search_providers.exa_search_provider import ExaSearchProvider
from arena.web.search_providers.mcp_search_provider import McpSearchProvider
from arena.web.search_providers.search_provider import SearchProvider
from arena.web.search_providers.tavily_search_provider import TavilySearchProvider
from arena.web.search_providers.wikipedia_search_provider import (
    WikipediaSearchProvider,
)
from arena.web.services.crawl_policy import CrawlPolicy
from arena.web.services.fact_check import FactCheckService
from arena.web.services.page import PageService
from arena.web.services.research import ResearchService
from arena.web.services.search import SearchService

logger = get_logger(__name__)


class AppContext:
    """
    Every app-wide object (stores, clients, mappers, loaded models) and the services
    built from them.

    Opened once per process by an entry point (the command line, which also runs the
    MCP server, or the UI) with `AppContext.open`, and closed when that entry point
    ends. Nothing else builds these objects.
    """

    def __init__(
        self,
        app_settings: AppSettings,
        database: Database,
        vector_store: VectorStore,
        http_client: HttpClient,
        llm_client: LlmClient,
        search_providers: Mapping[SearchProviderName, SearchProvider],
        public_web_client: PublicWebClient,
        crawl_policy: CrawlPolicy,
        web_search_mapper: WebSearchMapper,
        web_page_mapper: WebPageMapper,
    ) -> None:
        """
        :param app_settings: Settings the services are built with
        :param database: The SQLite database
        :param vector_store: The Qdrant connection
        :param http_client: The one outbound HTTP client
        :param llm_client: The one model client
        :param search_providers: Every search provider, by name
        :param public_web_client: Client that downloads from public addresses only
        :param crawl_policy: The robots.txt rules and per-host turns of page fetching
        :param web_search_mapper: Converts cached web searches
        :param web_page_mapper: Converts cached web pages
        """
        self._app_settings = app_settings
        self._database = database
        self._vector_store = vector_store
        self._http_client = http_client
        self._llm_client = llm_client
        self._search_providers = search_providers
        self._public_web_client = public_web_client
        self._crawl_policy = crawl_policy
        self._web_search_mapper = web_search_mapper
        self._web_page_mapper = web_page_mapper

    @classmethod
    @asynccontextmanager
    async def open(cls, app_settings: AppSettings) -> AsyncIterator[Self]:
        """
        Build the app-wide objects, and close them in reverse order on exit.

        Each `close` is pushed on the exit stack right after its object is built, so
        the exit, and a start that fails halfway, close what exists. When this grows
        past ~40 lines, move each feature's objects into a `_open_<feature>` step.

        :param app_settings: Settings of the whole app
        :return: The open context
        """
        async with AsyncExitStack() as exit_stack:
            database = Database(app_settings.database)
            exit_stack.push_async_callback(database.close)
            vector_store = VectorStore(app_settings.vector_store)
            exit_stack.push_async_callback(vector_store.close)
            http_client = HttpClient(app_settings.http_client)
            exit_stack.push_async_callback(http_client.close)
            llm_client = LlmClient(app_settings.llm, http_client)
            search_providers = cls._build_search_providers(
                http_client, app_settings.web
            )
            public_web_client = PublicWebClient(http_client)
            crawl_policy = CrawlPolicy(public_web_client)
            logger.info(
                "Started {} {} in {} environment",
                app_settings.app.name,
                app_settings.app.version,
                app_settings.environment.value,
            )
            yield cls(
                app_settings,
                database,
                vector_store,
                http_client,
                llm_client,
                search_providers,
                public_web_client,
                crawl_policy,
                WebSearchMapper(),
                WebPageMapper(),
            )
            logger.info("Shutting down {}", app_settings.app.name)

    def build_health_service(self) -> HealthService:
        """
        Build the service that checks the stores answer.

        :return: A health service over this context's stores
        """
        return HealthService(self._app_settings.app, self._database, self._vector_store)

    def build_search_service(self) -> SearchService:
        """
        Build the service that searches the web.

        :return: A search service over every search provider
        """
        return SearchService(
            self._app_settings.web,
            self._search_providers,
            self._database,
            self._web_search_mapper,
        )

    def build_page_service(self) -> PageService:
        """
        Build the service that fetches web pages.

        :return: A page service sharing the app's robots.txt rules and host turns
        """
        return PageService(
            self._app_settings.web,
            self._public_web_client,
            self._crawl_policy,
            PageExtractor(),
            self._database,
            self._web_page_mapper,
        )

    def build_research_service(self) -> ResearchService:
        """
        Build the service that researches a motion before a debate.

        :return: A research service over this context's model client and web search
        """
        return ResearchService(
            self._app_settings.llm,
            self._llm_client,
            self.build_search_service(),
            self.build_page_service(),
            JsonLinesFileHelper(),
        )

    def build_fact_check_service(self) -> FactCheckService:
        """
        Build the service that harvests fact checks into the fact-check archive.

        :return: A fact-check service; it can ask the Fact Check API only when the
            settings have its key
        """
        fact_check_api_key = self._app_settings.web.fact_check_api_key
        return FactCheckService(
            GoogleFactCheckClient(self._http_client, fact_check_api_key)
            if fact_check_api_key is not None
            else None,
            self.build_page_service(),
            ClaimReviewParser(),
            JsonLinesFileHelper(),
        )

    def build_motion_service(self) -> MotionService:
        """
        Build the service that loads the motion datasets.

        :return: A motion service over the local dataset files
        """
        return MotionService(MotionDatasetReader(), JsonLinesFileHelper())

    @staticmethod
    def _build_search_providers(
        http_client: HttpClient, web_settings: WebSettings
    ) -> dict[SearchProviderName, SearchProvider]:
        """
        Build one provider per search engine the app can ask: the free ones, and
        each one that needs an API key and has one in the settings.
        """
        mcp_search_provider_types: dict[SearchProviderName, type[McpSearchProvider]] = {
            SearchProviderName.TAVILY: TavilySearchProvider,
            SearchProviderName.EXA: ExaSearchProvider,
            SearchProviderName.BRAVE: BraveSearchProvider,
        }
        search_providers: dict[SearchProviderName, SearchProvider] = {
            SearchProviderName.DUCKDUCKGO: DuckDuckGoSearchProvider(),
            SearchProviderName.WIKIPEDIA: WikipediaSearchProvider(http_client),
        }
        for provider_name, provider_settings in web_settings.search_providers.items():
            search_providers[provider_name] = mcp_search_provider_types[provider_name](
                provider_settings.api_key
            )
        return search_providers

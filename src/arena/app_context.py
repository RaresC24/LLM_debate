import os
from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Self

from arena.config.logging import get_logger
from arena.config.settings import AppSettings, DebateSettings, WebSettings
from arena.database.database import Database
from arena.debate.checkers import (
    FactChecker,
    FakeFactChecker,
    FakeInsultChecker,
    FakeJudge,
    NoFactChecker,
)
from arena.debate.connections import (
    GuardrailInsultChecker,
    RubricJudge,
    VerifierFactChecker,
)
from arena.debate.e7 import E7Runner
from arena.debate.helper.motion_dataset_reader import MotionDatasetReader
from arena.debate.host import DebateHost, DebatePlayer
from arena.debate.memory import MemoryStrategy, SummaryMemory, TrimmingMemory
from arena.debate.models import E7SettingsModel, MemoryKind, Side
from arena.debate.players import Player
from arena.debate.services.motion import MotionService
from arena.helper.http_client import HttpClient
from arena.helper.json_lines_file_helper import JsonLinesFileHelper
from arena.helper.llm_client import LlmClient
from arena.helper.telemetry import TraceRecorder
from arena.models.safety import GuardrailBackend
from arena.rag.embeddings import LocalEmbedder, LocalReranker
from arena.rag.ingest import Ingestion
from arena.rag.retrieve import Retrieval
from arena.rag.settings import RagSettings
from arena.rag.store import EvidenceStore
from arena.services.access_policy import AccessPolicy
from arena.services.audit_log import AuditLogService
from arena.services.guardrail import (
    DetoxifyToxicityClassifier,
    FakeToxicityClassifier,
    GuardModelToxicityClassifier,
    GuardrailService,
    ToxicityClassifier,
)
from arena.services.health import HealthService
from arena.services.ledger import LedgerService
from arena.services.source_log import SourceLog
from arena.services.transcript import FakeTranscriptReader, TranscriptReader
from arena.services.write_token import WriteTokenService
from arena.tuning.constants import DEFAULT_JUDGE_MODEL, JUDGE_MODEL_ENV
from arena.tuning.verifier_client import default_base_url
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
from arena.web.services.research_coverage import ResearchCoverageService
from arena.web.services.search import SearchService

if TYPE_CHECKING:
    from arena.verifier.llm import LlmClientBackend
    from arena.verifier.settings import VerifierSettings
    from arena.verifier.tools import ToolBox
    from arena.verifier.verifier import Verifier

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
        toxicity_classifier: ToxicityClassifier,
        trace_recorder: TraceRecorder,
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
        :param toxicity_classifier: The guardrail's classifier, kept for its model
        :param trace_recorder: Where tool, resource and model calls are traced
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
        # A fake until the orchestrator's transcripts are merged.
        self._transcript_reader: TranscriptReader = FakeTranscriptReader()
        self._toxicity_classifier = toxicity_classifier
        self._source_log = SourceLog()
        self._trace_recorder = trace_recorder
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
            trace_recorder = TraceRecorder(cls._build_trace_path(app_settings))
            exit_stack.callback(trace_recorder.close)
            llm_client = LlmClient(app_settings.llm, http_client, trace_recorder)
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
                cls._build_toxicity_classifier(app_settings, llm_client),
                trace_recorder,
                search_providers,
                public_web_client,
                crawl_policy,
                WebSearchMapper(),
                WebPageMapper(),
            )
            logger.info("Shutting down {}", app_settings.app.name)

    @property
    def trace_recorder(self) -> TraceRecorder:
        """Where tool, resource and model calls are traced."""
        return self._trace_recorder

    @property
    def source_log(self) -> SourceLog:
        """Every source the verifier received, per debate, to check its quotes."""
        return self._source_log

    @property
    def transcript_reader(self) -> TranscriptReader:
        """Where the debate transcripts come from, for the MCP resources."""
        return self._transcript_reader

    def build_health_service(self) -> HealthService:
        """
        Build the service that checks the stores answer.

        :return: A health service over this context's stores
        """
        return HealthService(
            self._app_settings.app,
            self._database,
            self._vector_store,
            self._llm_client,
            self._app_settings.llm.base_url,
        )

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

    def build_research_coverage_service(self) -> ResearchCoverageService:
        """
        Build the service that measures golden set G5's coverage.

        :return: A coverage service that searches the evidence store with the
            verifier's retrieval method and asks the research model
        """
        return ResearchCoverageService(
            self._app_settings.llm,
            self._llm_client,
            self.rag_retrieval,
            self.verifier_settings.retrieval_method,
            JsonLinesFileHelper(),
        )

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

    def build_ledger_service(self) -> LedgerService:
        """
        Build the service that reads and writes the claim ledger.

        :return: A ledger service over this context's database
        """
        return LedgerService(self._database)

    def build_access_policy(self) -> AccessPolicy:
        """
        Build the policy that says which role may call which tool.

        :return: The policy for this context's settings
        """
        return AccessPolicy(self._app_settings.policy.grounded_debaters)

    def build_write_token_service(self) -> WriteTokenService:
        """
        Build the service that signs and checks write tokens.

        :return: A write-token service with this context's secret
        """
        return WriteTokenService(
            self._app_settings.policy.write_token_secret,
            self._app_settings.policy.write_token_ttl_seconds,
        )

    def build_audit_log_service(self) -> AuditLogService:
        """
        Build the service that appends to the audit log.

        :return: An audit log service over this context's database
        """
        return AuditLogService(self._database)

    def build_guardrail_service(self) -> GuardrailService:
        """
        Build the service that checks each turn for toxicity.

        :return: A guardrail service over the configured classifier
        """
        return GuardrailService(
            self._toxicity_classifier,
            self._app_settings.guardrail.backend,
            self._app_settings.guardrail.conduct_penalty_points,
        )

    @staticmethod
    def _build_trace_path(app_settings: AppSettings) -> Path | None:
        """One trace file per process, named by its start time; None when off."""
        if not app_settings.telemetry.enabled:
            return None
        started_at = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        return (
            Path(app_settings.telemetry.trace_directory)
            / f"trace-{started_at}-{os.getpid()}.jsonl"
        )

    @staticmethod
    def _build_toxicity_classifier(
        app_settings: AppSettings, llm_client: LlmClient
    ) -> ToxicityClassifier:
        """Build the configured classifier; Detoxify loads its model on first use."""
        guardrail_settings = app_settings.guardrail
        if guardrail_settings.backend is GuardrailBackend.DETOXIFY:
            return DetoxifyToxicityClassifier(guardrail_settings.detoxify_threshold)
        if guardrail_settings.backend is GuardrailBackend.GUARD_MODEL:
            return GuardModelToxicityClassifier(
                llm_client, guardrail_settings.guard_model
            )
        return FakeToxicityClassifier()

    def build_verifier_backend(self, model_name: str) -> "LlmClientBackend":
        """
        Build the verifier's connection to one model, over the shared model client.

        :param model_name: Model to ask, as the model server names it
        :return: A chat backend for the verifier's agents
        """
        # imported here: the verifier loads LangGraph, which other commands don't need
        from arena.verifier.llm import LlmClientBackend

        return LlmClientBackend(self._llm_client, model_name)

    def build_verifier(self, tools: "ToolBox") -> "Verifier":
        """
        Build verifier C with the verifier settings: the LLM claim extractor, then the
        agent for each claim.

        :param tools: The tools the agent may call: the MCP server's, opened with
            `arena.verifier.mcp_tools.open_mcp_tools`, or test fakes
        :return: The verifier
        """
        from arena.verifier.verifier import make_verifier

        settings = self.verifier_settings
        return make_verifier(
            self.build_verifier_backend(settings.model),
            tools,
            think=settings.think,
            max_calls=settings.max_tool_calls,
            samples=settings.samples,
        )

    @property
    def verifier_settings(self) -> "VerifierSettings":
        """The verifier's model and limits."""
        return self._app_settings.verifier

    @property
    def http_client(self) -> HttpClient:
        """The shared HTTP client for integrations that read external sources."""
        return self._http_client

    @property
    def rag_settings(self) -> RagSettings:
        """The active retrieval and indexing profile."""
        return self._app_settings.rag

    @cached_property
    def rag_store(self) -> EvidenceStore:
        """RAG collections built over the open Qdrant connection."""
        return EvidenceStore(
            self._vector_store.qdrant_client,
            self.rag_settings,
            embedded=self._app_settings.vector_store.local_path is not None,
        )

    @cached_property
    def _rag_embedder(self) -> LocalEmbedder:
        return LocalEmbedder(self.rag_settings)

    @cached_property
    def rag_ingestion(self) -> Ingestion:
        """Share the embedding cache and collection checks with retrieval."""
        return Ingestion(self.rag_store, self._rag_embedder, self.rag_settings)

    @cached_property
    def rag_retrieval(self) -> Retrieval:
        """Build the retrieval service without loading model weights at startup."""
        return Retrieval(
            self.rag_store,
            self._rag_embedder,
            LocalReranker(self.rag_settings),
            self._llm_client,
            self.rag_settings,
        )

    def build_debate_memory(
        self, memory_kind: MemoryKind, seed: int | None = None
    ) -> MemoryStrategy:
        """
        Build what the players of a debate remember with.

        :param memory_kind: The summary, or only the last speeches
        :param seed: Makes the summaries repeatable; None leaves them random
        :return: The memory
        """
        if memory_kind is MemoryKind.TRIMMING:
            return TrimmingMemory()
        return SummaryMemory(
            self._llm_client, self._app_settings.debate.model_name, seed
        )

    @property
    def debate_settings(self) -> DebateSettings:
        """The debaters' model and where debates are saved."""
        return self._app_settings.debate

    @property
    def judge_model_name(self) -> str:
        """The judge's model: our setting, or the one P6's own judge command uses."""
        return (
            self._app_settings.debate.judge_model_name
            or os.getenv(JUDGE_MODEL_ENV)
            or DEFAULT_JUDGE_MODEL
        )

    @asynccontextmanager
    async def open_verifier(self) -> AsyncIterator["Verifier"]:
        """
        Open verifier C with the debate-tools server's search tools, and close the
        tools on exit.

        :return: The verifier
        """
        from arena.verifier.mcp_tools import open_mcp_tools

        method = self.verifier_settings.retrieval_method
        async with open_mcp_tools(self, method) as tools:
            yield self.build_verifier(tools)

    def build_debate_host(
        self, use_fakes: bool, memory_kind: MemoryKind = MemoryKind.SUMMARY
    ) -> DebateHost:
        """
        Build the host that runs a debate, with P4's fact-checker, P3's insult check
        and P6's judge.

        :param use_fakes: Use made-up verdicts and scores instead, only for testing
        :param memory_kind: What the players remember of the debate
        :return: A host that uses this context's model client
        """
        save_file = self.debate_settings.save_file
        memory = self.build_debate_memory(memory_kind)
        if use_fakes:
            return DebateHost(
                players=self._build_players(),
                memory=memory,
                fact_checker=FakeFactChecker(),
                insult_checker=FakeInsultChecker(),
                judge=FakeJudge(),
                save_file=save_file,
            )
        return DebateHost(
            players=self._build_players(),
            memory=memory,
            fact_checker=VerifierFactChecker(self.open_verifier),
            insult_checker=GuardrailInsultChecker(self.build_guardrail_service()),
            judge=RubricJudge(self.judge_model_name, default_base_url()),
            save_file=save_file,
        )

    def _build_players(self, seed: int | None = None) -> dict[Side, DebatePlayer]:
        """Build both debaters; they use the same model."""
        model_name = self.debate_settings.model_name
        return {
            "PRO": Player("PRO", self._llm_client, model_name, seed),
            "CON": Player("CON", self._llm_client, model_name, seed),
        }

    def build_e7_settings(self, rounds: int, use_fakes: bool) -> E7SettingsModel:
        """
        Collect what must stay the same during one run of E7.

        :param rounds: How many speeches each side gives
        :param use_fakes: Whether the verdicts and scores are made up
        :return: The settings, saved beside the results
        """
        verifier_settings = self.verifier_settings
        return E7SettingsModel(
            rounds=rounds,
            is_fake=use_fakes,
            debater_model=self.debate_settings.model_name,
            verifier_model=verifier_settings.model,
            judge_model=self.judge_model_name,
            insult_checker=self._app_settings.guardrail.backend.value,
            verifier_think=verifier_settings.think,
            verifier_tool_calls=verifier_settings.max_tool_calls,
            verifier_samples=verifier_settings.samples,
            retrieval_method=verifier_settings.retrieval_method.value,
        )

    def build_e7_runner(self, folder: Path, rounds: int, use_fakes: bool) -> E7Runner:
        """
        Build the runner of E7, our main experiment.

        :param folder: Where the debates and results are saved
        :param rounds: How many speeches each side gives
        :param use_fakes: Use made-up verdicts and scores, only for testing
        :return: The runner
        """

        def build_fact_checker(run_label: str) -> FactChecker:
            if use_fakes:
                return FakeFactChecker()
            return VerifierFactChecker(self.open_verifier, run_label)

        def build_host(seed: int, is_live: bool) -> DebateHost:
            run_label = f"e7-{'live' if is_live else 'silent'}-seed{seed} "
            return DebateHost(
                players=self._build_players(seed),
                memory=self.build_debate_memory(MemoryKind.SUMMARY, seed),
                fact_checker=(
                    build_fact_checker(run_label) if is_live else NoFactChecker()
                ),
                insult_checker=(
                    FakeInsultChecker()
                    if use_fakes
                    else GuardrailInsultChecker(self.build_guardrail_service())
                ),
                judge=(
                    FakeJudge()
                    if use_fakes
                    else RubricJudge(
                        self.judge_model_name, default_base_url(), write_summary=False
                    )
                ),
                save_file=folder / "debates.sqlite",
                run_label=run_label,
            )

        return E7Runner(
            build_host=build_host,
            build_fact_checker=build_fact_checker,
            folder=folder,
            settings=self.build_e7_settings(rounds, use_fakes),
        )

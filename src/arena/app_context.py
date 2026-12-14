from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Self

from arena.config.logging import get_logger
from arena.config.settings import AppSettings
from arena.database.database import Database
from arena.debate.checkers import (
    FakeFactChecker,
    FakeInsultChecker,
    FakeJudge,
    NoFactChecker,
    NoInsultChecker,
    NoJudge,
)
from arena.debate.host import DebateHost
from arena.debate.memory import MemoryStrategy, SummaryMemory, TrimmingMemory
from arena.debate.models import MemoryKind
from arena.debate.players import Player
from arena.helper.http_client import HttpClient
from arena.helper.llm_client import LlmClient
from arena.services.health import HealthService
from arena.vector_store.vector_store import VectorStore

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
    ) -> None:
        """
        :param app_settings: Settings the services are built with
        :param database: The SQLite database
        :param vector_store: The Qdrant connection
        :param http_client: The one outbound HTTP client
        :param llm_client: The one model client
        """
        self._app_settings = app_settings
        self._database = database
        self._vector_store = vector_store
        self._http_client = http_client
        self._llm_client = llm_client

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
            logger.info(
                "Started {} {} in {} environment",
                app_settings.app.name,
                app_settings.app.version,
                app_settings.environment.value,
            )
            yield cls(app_settings, database, vector_store, http_client, llm_client)
            logger.info("Shutting down {}", app_settings.app.name)

    def build_health_service(self) -> HealthService:
        """
        Build the service that checks the stores answer.

        :return: A health service over this context's stores
        """
        return HealthService(self._app_settings.app, self._database, self._vector_store)

    def build_debate_memory(self, memory_kind: MemoryKind) -> MemoryStrategy:
        """
        Build what the players of a debate remember with.

        :param memory_kind: The summary, or only the last speeches
        :return: The memory
        """
        if memory_kind is MemoryKind.TRIMMING:
            return TrimmingMemory()
        return SummaryMemory(self._llm_client, self._app_settings.debate.model_name)

    def build_debate_host(
        self, use_fakes: bool, memory_kind: MemoryKind = MemoryKind.SUMMARY
    ) -> DebateHost:
        """
        Build the host that runs a debate. The real fact-checker, insult check and
        judge are plugged in here.

        :param use_fakes: Use made-up verdicts and scores, only for testing; without
            them nothing is checked and nobody wins
        :param memory_kind: What the players remember of the debate
        :return: A host that uses this context's model client
        """
        debate_settings = self._app_settings.debate
        model_name = debate_settings.model_name
        return DebateHost(
            players={
                "PRO": Player("PRO", self._llm_client, model_name),
                "CON": Player("CON", self._llm_client, model_name),
            },
            memory=self.build_debate_memory(memory_kind),
            fact_checker=FakeFactChecker() if use_fakes else NoFactChecker(),
            insult_checker=FakeInsultChecker() if use_fakes else NoInsultChecker(),
            judge=FakeJudge() if use_fakes else NoJudge(),
            save_file=debate_settings.save_file,
        )

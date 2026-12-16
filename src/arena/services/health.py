from arena.config.settings import AppInfoSettings
from arena.database.database import Database
from arena.helper.llm_client import LlmClient
from arena.models.health import HealthResponseModel, ModelServerHealthModel
from arena.vector_store.vector_store import VectorStore


class HealthService:
    """Tell whether the app can do its work: both stores answer. Built per call."""

    def __init__(
        self,
        app_info_settings: AppInfoSettings,
        database: Database,
        vector_store: VectorStore,
        llm_client: LlmClient,
        llm_base_url: str,
    ) -> None:
        """
        :param app_info_settings: Name and version reported back
        :param database: Database that must answer for the app to be healthy
        :param vector_store: Vector store that must answer for the app to be healthy
        :param llm_client: Client of the model server the agents need
        :param llm_base_url: URL of the model server, reported back
        """
        self._app_info_settings = app_info_settings
        self._database = database
        self._vector_store = vector_store
        self._llm_client = llm_client
        self._llm_base_url = llm_base_url

    async def check_health(self) -> HealthResponseModel:
        """
        Check that the database and the vector store answer, then report the app's
        identity.

        :return: The app's name and version
        :raises AppException: DATABASE_UNAVAILABLE when the database doesn't answer;
            VECTOR_STORE_UNAVAILABLE when Qdrant doesn't answer
        """
        await self._database.check_connection()
        await self._vector_store.check_connection()
        return HealthResponseModel(
            name=self._app_info_settings.name, version=self._app_info_settings.version
        )

    async def check_model_server(self) -> ModelServerHealthModel:
        """
        Check that Ollama or LM Studio answers, and list the models it offers.

        Separate from `check_health`: the debate tools work without a model server,
        the debate itself doesn't.

        :return: The server's URL and models
        :raises AppException: EXTERNAL_SERVICE_UNREACHABLE when it isn't running;
            EXTERNAL_REQUEST_FAILED when it answers with an error
        """
        models = await self._llm_client.list_models()
        return ModelServerHealthModel(base_url=self._llm_base_url, models=models)

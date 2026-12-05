from arena.config.settings import AppInfoSettings
from arena.database.database import Database
from arena.models.health import HealthResponseModel
from arena.vector_store.vector_store import VectorStore


class HealthService:
    """Tell whether the app can do its work: both stores answer. Built per call."""

    def __init__(
        self,
        app_info_settings: AppInfoSettings,
        database: Database,
        vector_store: VectorStore,
    ) -> None:
        """
        :param app_info_settings: Name and version reported back
        :param database: Database that must answer for the app to be healthy
        :param vector_store: Vector store that must answer for the app to be healthy
        """
        self._app_info_settings = app_info_settings
        self._database = database
        self._vector_store = vector_store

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

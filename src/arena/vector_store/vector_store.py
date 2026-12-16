from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import ApiException

from arena.config.logging import get_logger
from arena.config.settings import VectorStoreSettings
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException

logger = get_logger(__name__)

VECTOR_STORE_TIMEOUT_SECONDS = 30


class VectorStore:
    """
    The app's connection to Qdrant, which holds the evidence vectors.

    Created once at startup and closed at shutdown; only repositories use its client.
    No request is sent before the first query.
    """

    def __init__(self, vector_store_settings: VectorStoreSettings) -> None:
        """
        :param vector_store_settings: Qdrant URL and API key
        """
        if vector_store_settings.local_path is not None:
            self._qdrant_client = AsyncQdrantClient(
                location=":memory:"
                if vector_store_settings.local_path == ":memory:"
                else None,
                path=None
                if vector_store_settings.local_path == ":memory:"
                else vector_store_settings.local_path,
            )
            return
        api_key = vector_store_settings.api_key
        # The health check reports an unreachable server; the version check would
        # only add a warning from a background thread at every start.
        self._qdrant_client = AsyncQdrantClient(
            url=vector_store_settings.url,
            api_key=api_key.get_secret_value() if api_key is not None else None,
            timeout=VECTOR_STORE_TIMEOUT_SECONDS,
            check_compatibility=False,
        )

    @property
    def qdrant_client(self) -> AsyncQdrantClient:
        """The Qdrant client, for repositories only."""
        return self._qdrant_client

    async def check_connection(self) -> None:
        """
        List the collections to prove Qdrant answers.

        :raises AppException: VECTOR_STORE_UNAVAILABLE when it doesn't
        """
        try:
            await self._qdrant_client.get_collections()
        except ApiException as error:
            logger.exception("Vector store connection check failed")
            raise AppException(AppErrorCode.VECTOR_STORE_UNAVAILABLE) from error

    async def close(self) -> None:
        """
        Close the connections the client holds.
        """
        await self._qdrant_client.close()

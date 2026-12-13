from collections.abc import Iterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import SecretStr
from qdrant_client.http.exceptions import ResponseHandlingException

from arena.config.settings import VectorStoreSettings
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.vector_store.vector_store import VectorStore

QDRANT_CLIENT_PATH = "arena.vector_store.vector_store.AsyncQdrantClient"
QDRANT_URL = "http://qdrant.test:6333"


class TestVectorStore:
    @pytest.fixture
    def qdrant_client_class_mock(self) -> Iterator[MagicMock]:
        with patch(QDRANT_CLIENT_PATH) as qdrant_client_class_mock:
            qdrant_client_class_mock.return_value = AsyncMock()
            yield qdrant_client_class_mock

    def test_builds_the_client_without_a_version_check(
        self, qdrant_client_class_mock: MagicMock
    ) -> None:
        VectorStore(VectorStoreSettings(url=QDRANT_URL, api_key=SecretStr("fake-key")))

        qdrant_client_kwargs = qdrant_client_class_mock.call_args.kwargs
        assert qdrant_client_kwargs["url"] == QDRANT_URL
        assert qdrant_client_kwargs["api_key"] == "fake-key"
        assert qdrant_client_kwargs["check_compatibility"] is False

    @pytest.mark.asyncio
    async def test_check_connection_lists_the_collections(
        self, qdrant_client_class_mock: MagicMock
    ) -> None:
        vector_store = VectorStore(VectorStoreSettings(url=QDRANT_URL))

        await vector_store.check_connection()

        qdrant_client_class_mock.return_value.get_collections.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_check_connection_raises_vector_store_unavailable_when_qdrant_is_down(
        self, qdrant_client_class_mock: MagicMock
    ) -> None:
        qdrant_client_class_mock.return_value.get_collections.side_effect = (
            ResponseHandlingException(ConnectionError("connection refused"))
        )
        vector_store = VectorStore(VectorStoreSettings(url=QDRANT_URL))

        with pytest.raises(AppException) as error:
            await vector_store.check_connection()

        assert error.value.error_code == AppErrorCode.VECTOR_STORE_UNAVAILABLE

    @pytest.mark.asyncio
    async def test_close_closes_the_client(
        self, qdrant_client_class_mock: MagicMock
    ) -> None:
        vector_store = VectorStore(VectorStoreSettings(url=QDRANT_URL))

        await vector_store.close()

        qdrant_client_class_mock.return_value.close.assert_awaited_once()

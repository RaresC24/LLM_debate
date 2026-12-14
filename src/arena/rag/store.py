import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any
from warnings import catch_warnings, filterwarnings

from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import ApiException

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.rag.models import Corpus, SearchFilters
from arena.rag.settings import RagSettings

DENSE = "dense"
SPARSE = "sparse"
BM25 = "bm25"
VECTOR_SIZE = 1024  # BGE-M3 and Qwen3-Embedding-0.6B
SCHEMA_VERSION = 1
KEYWORD_FIELDS = (
    "motion",
    "domain",
    "debate_id",
    "document_id",
    "minhash_bands",
    "dedup_key",
)


def match(key: str, value: str | int | bool) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def search_filter(filters: SearchFilters) -> models.Filter:
    conditions: list[models.Condition] = [match("ready", True)]
    conditions.extend(
        match(key, value)
        for key, value in (
            ("motion", filters.motion),
            ("domain", filters.domain.lower() if filters.domain else None),
            ("debate_id", filters.debate_id),
        )
        if value is not None
    )
    if filters.published_from is not None or filters.published_to is not None:
        conditions.append(
            models.FieldCondition(
                key="published_at",
                range=models.DatetimeRange(
                    gte=filters.published_from, lte=filters.published_to
                ),
            )
        )
    return models.Filter(must=conditions)


class EvidenceStore:
    """Own the three RAG collections over the app's shared Qdrant client."""

    def __init__(self, client: AsyncQdrantClient, settings: RagSettings) -> None:
        self.client = client
        self.settings = settings
        self._checked: set[Corpus] = set()
        self._initialized: set[Corpus] = set()
        self._schema_lock = asyncio.Lock()

    def name(self, corpus: Corpus) -> str:
        prefix = self.settings.index_prefix
        return f"{prefix}_{corpus.value}" if prefix else corpus.value

    def _profile(self) -> dict[str, Any]:
        settings = self.settings
        return {
            "schema": SCHEMA_VERSION,
            "embedding_model": settings.embedding_model,
            "chunker": settings.chunker.value,
            "semantic_threshold": settings.semantic_threshold,
            "bm25_average_length": settings.bm25_average_length,
        }

    @asynccontextmanager
    async def operation(self, corpus: Corpus) -> AsyncIterator[str]:
        name = self.name(corpus)
        try:
            yield name
        except ApiException as error:
            raise AppException(
                AppErrorCode.VECTOR_STORE_QUERY_FAILED, [{"collection": name}]
            ) from error

    async def ready(self, corpus: Corpus, *, create: bool = False) -> bool:
        if corpus in (self._initialized if create else self._checked):
            return True
        async with self._schema_lock, self.operation(corpus) as name:
            if corpus in (self._initialized if create else self._checked):
                return True
            if not await self.client.collection_exists(name):
                if not create:
                    return False
                await self._create(name)
            info = await self.client.get_collection(name)
            if (info.config.metadata or {}).get("arena_rag") != self._profile():
                raise ValueError(
                    f"Qdrant collection {name!r} has a different RAG profile. "
                    "Use that profile or set a different RAG__INDEX_PREFIX."
                )
            if create:
                await self._ensure_indexes(name, info.payload_schema)
                self._initialized.add(corpus)
            self._checked.add(corpus)
        return True

    async def _create(self, name: str) -> None:
        try:
            await self.client.create_collection(
                name,
                vectors_config={
                    DENSE: models.VectorParams(
                        size=VECTOR_SIZE, distance=models.Distance.COSINE
                    )
                },
                sparse_vectors_config={
                    SPARSE: models.SparseVectorParams(),
                    BM25: models.SparseVectorParams(modifier=models.Modifier.IDF),
                },
                hnsw_config=models.HnswConfigDiff(
                    m=self.settings.hnsw_m,
                    ef_construct=self.settings.hnsw_ef_construct,
                ),
                metadata={"arena_rag": self._profile()},
            )
        except ApiException:
            # Another process can create the same collection between check and write.
            if not await self.client.collection_exists(name):
                raise

    async def _ensure_indexes(
        self, name: str, applied: dict[str, models.PayloadIndexInfo]
    ) -> None:
        # Embedded Qdrant evaluates the same filters without building indexes.
        with catch_warnings():
            filterwarnings("ignore", message="Payload indexes have no effect.*")
            fields = {
                **dict.fromkeys(KEYWORD_FIELDS, models.PayloadSchemaType.KEYWORD),
                "chunk_index": models.PayloadSchemaType.INTEGER,
                "published_at": models.PayloadSchemaType.DATETIME,
                "ready": models.PayloadSchemaType.BOOL,
            }
            for field, schema in fields.items():
                if field not in applied:
                    await self.client.create_payload_index(name, field, schema)

    async def duplicate_candidates(
        self, corpus: Corpus, key: str, bands: list[str]
    ) -> AsyncGenerator[models.Record, None]:
        selection = models.Filter(
            must=[
                match("ready", True),
                match("dedup_key", key),
                match("chunk_index", 0),
                models.FieldCondition(
                    key="minhash_bands", match=models.MatchAny(any=bands)
                ),
            ]
        )
        offset = None
        async with self.operation(corpus) as name:
            while True:
                points, offset = await self.client.scroll(
                    name,
                    scroll_filter=selection,
                    offset=offset,
                    with_payload=["document_id", "minhash", "chunk_count"],
                )
                for point in points:
                    yield point
                if offset is None:
                    break

    async def chunk_count(self, corpus: Corpus, document_id: str) -> int:
        async with self.operation(corpus) as name:
            result = await self.client.count(
                name,
                count_filter=models.Filter(must=[match("document_id", document_id)]),
            )
            return result.count

    async def upsert(
        self, corpus: Corpus, document_id: str, points: Sequence[models.PointStruct]
    ) -> None:
        async with self.operation(corpus) as name:
            for start in range(0, len(points), 64):
                await self.client.upsert(
                    name, list(points[start : start + 64]), wait=True
                )
            # Searches and deduplication can see only documents whose writes finished.
            await self.client.set_payload(
                name,
                {"ready": True},
                points=models.Filter(must=[match("document_id", document_id)]),
                wait=True,
            )

    async def snapshot(self, corpus: Corpus) -> str:
        if not await self.ready(corpus):
            raise ValueError(f"No Qdrant collection {self.name(corpus)!r} to snapshot")
        async with self.operation(corpus) as name:
            snapshot = await self.client.create_snapshot(name, wait=True)
            if snapshot is None:
                raise RuntimeError(f"Qdrant did not return a snapshot for {name}")
            return snapshot.name

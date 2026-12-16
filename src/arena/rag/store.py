import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any

from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import ApiException

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException

from .constants import (
    BM25,
    DENSE,
    SCHEMA_VERSION,
    SPARSE,
    UPSERT_BATCH_SIZE,
    VECTOR_SIZE,
)
from .models import Corpus, SearchFilters
from .settings import RagSettings

KEYWORD_FIELDS = (
    "motion",
    "domain",
    "debate_id",
    "document_id",
    "minhash_bands",
    "dedup_key",
)


def match(key: str, value: str | int | bool) -> models.FieldCondition:
    """Make one exact-match condition on a Qdrant payload field.

    Args:
        key: Name of the payload field.
        value: Expected string, integer, or boolean value.

    Returns:
        A condition that can be included in a Qdrant filter.
    """
    # Building a condition is local; Qdrant evaluates it when a request uses it.
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def search_filter(filters: SearchFilters) -> models.Filter:
    """Translate search constraints into a Qdrant payload filter.

    Args:
        filters: Validated motion, domain, debate, and publication date constraints.

    Returns:
        An AND filter that always requires ready points.
    """
    # A document becomes visible after the write publishes its ready flag.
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

    def __init__(
        self,
        client: AsyncQdrantClient,
        settings: RagSettings,
        *,
        embedded: bool = False,
    ) -> None:
        """Keep the shared client and initialize collection bookkeeping.

        Args:
            client: Open asynchronous Qdrant client owned by the app.
            settings: RAG collection and search configuration.
            embedded: Whether Qdrant runs in process without server indexes.
        """
        # The constructor records dependencies before any collection operation runs.
        self.client = client
        self.settings = settings
        self.embedded = embedded
        self._checked: set[Corpus] = set()
        self._initialized: set[Corpus] = set()
        self._schema_lock = asyncio.Lock()

    def name(self, corpus: Corpus) -> str:
        """Resolve a corpus to its physical Qdrant collection name.

        Args:
            corpus: Logical evidence, fact-check, or ledger corpus.

        Returns:
            A collection name with the configured prefix, when present.
        """
        # Prefixes let independent indexing profiles use separate collections.
        prefix = self.settings.index_prefix
        return f"{prefix}_{corpus.value}" if prefix else corpus.value

    def _profile(self) -> dict[str, Any]:
        """Describe the indexing settings saved on a collection.

        Args:
            self: Store holding the active RAG settings.

        Returns:
            A metadata dictionary for checking profile compatibility.
        """
        # Compare settings that affect the stored passages or their search vectors.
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
        """Supply a collection name and translate Qdrant API errors.

        Args:
            corpus: Logical collection used by the wrapped operation.

        Yields:
            the physical name to the async with block.
        """
        # Exceptions raised inside the caller's block are routed back through yield.
        name = self.name(corpus)
        try:
            yield name
        except ApiException as error:
            raise AppException(
                AppErrorCode.VECTOR_STORE_QUERY_FAILED, [{"collection": name}]
            ) from error

    async def ready(self, corpus: Corpus, *, create: bool = False) -> bool:
        """Check compatibility and optionally prepare a collection for writes.

        Args:
            corpus: Logical collection to check.
            create: Allow creating the collection and preparing server payload indexes.

        Returns:
            True for a compatible collection, False if missing without create. Raises on
            mismatch.
        """
        # Check the cache again inside the lock in case another task initialized the
        # corpus.
        if corpus in (self._initialized if create else self._checked):
            return True
        async with self._schema_lock, self.operation(corpus) as name:
            # Another task may have completed setup while this one waited for the lock.
            if corpus in (self._initialized if create else self._checked):
                return True
            if not await self.client.collection_exists(name):
                if not create:
                    return False
                await self._create(name)
            info = await self.client.get_collection(name)
            # Stored vectors and chunks must have been built with this index profile.
            if (info.config.metadata or {}).get("arena_rag") != self._profile():
                raise ValueError(
                    f"Qdrant collection {name!r} has a different RAG profile. "
                    "Use that profile or set a different RAG__INDEX_PREFIX."
                )
            if create:
                if not self.embedded:
                    await self._ensure_indexes(name, info.payload_schema)
                self._initialized.add(corpus)
            self._checked.add(corpus)
        return True

    async def _create(self, name: str) -> None:
        """Create the collection with the RAG vector schema and metadata.

        Args:
            name: Physical collection name to create.
        """
        # Use cosine for dense vectors and enable Qdrant IDF only for BM25.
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
        """Create missing Qdrant server indexes on filterable payload fields.

        Args:
            name: Physical collection name.
            applied: Existing payload index schema reported by Qdrant.
        """
        # Group exact-match fields as keywords and assign types to other payload fields.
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
        """Stream possible duplicate documents from the same scope.

        Args:
            corpus: Collection to scroll.
            key: Deduplication scope key for the incoming document.
            bands: The incoming document's MinHash band strings.

        Yields:
            first-chunk Qdrant records for ingestion to compare.
        """
        # One matching band nominates a candidate. Ingestion checks the full signature.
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
                # The returned offset is the continuation token for the next page.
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
        """Count the stored passages belonging to one document.

        Args:
            corpus: Logical collection to count in.
            document_id: Whole-document identifier stored in each passage payload.

        Returns:
            The number of Qdrant points with that document ID.
        """
        # Ingestion compares this actual count with the first chunk's expected count.
        async with self.operation(corpus) as name:
            result = await self.client.count(
                name,
                count_filter=models.Filter(must=[match("document_id", document_id)]),
            )
            return result.count

    async def upsert(
        self, corpus: Corpus, document_id: str, points: Sequence[models.PointStruct]
    ) -> None:
        """Write passage points and publish them as ready after all batches succeed.

        Args:
            corpus: Destination collection.
            document_id: Identifier used to mark all passages of the document ready.
            points: Points containing passage IDs, vectors, and payloads.
        """
        # Await each batch before setting the flag required by search and deduplication.
        async with self.operation(corpus) as name:
            for start in range(0, len(points), UPSERT_BATCH_SIZE):
                await self.client.upsert(
                    name, list(points[start : start + UPSERT_BATCH_SIZE]), wait=True
                )
            # Searches and deduplication can see only documents whose writes finished.
            await self.client.set_payload(
                name,
                {"ready": True},
                points=models.Filter(must=[match("document_id", document_id)]),
                wait=True,
            )

    async def snapshot(self, corpus: Corpus) -> str:
        """Ask Qdrant to snapshot an existing server collection.

        Args:
            corpus: Logical collection to back up.

        Returns:
            The server's snapshot name. Raises for embedded or missing collections.
        """
        # Check server mode before requesting an operation embedded Qdrant does not
        # support.
        if self.embedded:
            raise ValueError("Snapshots require a Qdrant server")
        if not await self.ready(corpus):
            raise ValueError(f"No Qdrant collection {self.name(corpus)!r} to snapshot")
        async with self.operation(corpus) as name:
            snapshot = await self.client.create_snapshot(name, wait=True)
            if snapshot is None:
                raise RuntimeError(f"Qdrant did not return a snapshot for {name}")
            return snapshot.name

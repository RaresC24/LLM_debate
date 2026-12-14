import asyncio
import json
import re
import unicodedata
from contextlib import aclosing
from hashlib import blake2b, sha256
from random import Random
from typing import Literal
from uuid import NAMESPACE_URL, uuid5

from pydantic import BaseModel
from qdrant_client import models

from .chunking import chunk_spans
from .constants import (
    BM25,
    CONTEXT_HEADER_LIMIT,
    DENSE,
    MINHASH_SIZE,
    NEAR_DUPLICATE_THRESHOLD,
    SPARSE,
)
from .embeddings import WORD, Embedder, bm25_vector
from .models import Chunk, Chunking, Corpus, Document, SourceMetadata
from .settings import RagSettings
from .store import EvidenceStore

MINHASH_PRIME = (1 << 61) - 1
BAND_SIZE = 4
SPACE = re.compile(r"\s+")


def _permutations() -> tuple[tuple[int, int], ...]:
    """Generate reproducible coefficient pairs for MinHash.

    Returns:
        A tuple of pairs reused for every document fingerprint.
    """
    # Using the same seed keeps signatures comparable across runs.
    random = Random(42)
    return tuple(
        (random.randrange(1, MINHASH_PRIME), random.randrange(MINHASH_PRIME))
        for _ in range(MINHASH_SIZE)
    )


PERMUTATIONS = _permutations()


def normalize_text(text: str) -> str:
    """Make document text consistent before hashing and finding offsets.

    Args:
        text: Raw document text.

    Returns:
        NFC-normalized text with runs of whitespace collapsed and edges trimmed.
    """
    # Normalize before slicing so stored offsets use the same text as the fingerprint.
    return SPACE.sub(" ", unicodedata.normalize("NFC", text)).strip()


def fingerprint(text: str) -> list[int]:
    """Build a compact signature of a document's word sequence.

    Args:
        text: Whole normalized document to fingerprint.

    Returns:
        A list of MinHash minima used to estimate shingle overlap.
    """
    # Use overlapping four-term shingles to represent repeated wording.
    terms = WORD.findall(text.casefold())
    shingles = (
        {" ".join(terms[n : n + 4]) for n in range(max(1, len(terms) - 3))}
        if terms
        else {text}
    )
    # Stable shingle hashes let the same wording receive the same input numbers.
    hashes = [
        int.from_bytes(blake2b(shingle.encode(), digest_size=8).digest(), "big")
        % MINHASH_PRIME
        for shingle in shingles
    ]
    return [
        # Keep one minimum per coefficient pair, across all of the shingle hashes.
        min((a * digest + b) % MINHASH_PRIME for digest in hashes)
        for a, b in PERMUTATIONS
    ]


def _bands(signature: list[int]) -> list[str]:
    """Break a MinHash signature into keys for duplicate candidate lookup.

    Args:
        signature: Full ordered sequence of MinHash values.

    Returns:
        Band strings that include the starting position of each group.
    """
    # Including the starting position keeps different bands from matching by accident.
    return [
        f"{start}:" + ".".join(map(str, signature[start : start + BAND_SIZE]))
        for start in range(0, len(signature), BAND_SIZE)
    ]


def _dedup_key(corpus: Corpus, document: Document) -> str:
    """Choose which existing documents can be compared for duplication.

    Args:
        corpus: Determines what scope fields are needed.
        document: Supplies motion, domain, and any corpus-specific metadata.

    Returns:
        A stable hash representing the scope.
    """
    # Fact checks and ledger entries with different claim metadata may need to stay
    # separate.
    scope = [document.motion, document.domain]
    if corpus is Corpus.FACTCHECKS:
        scope.extend((document.claim, document.verdict))
    elif corpus is Corpus.LEDGER:
        scope.extend(
            (document.debate_id, document.url, document.claim, document.verdict)
        )
    return sha256(json.dumps(scope, ensure_ascii=False).encode()).hexdigest()


class IngestResult(BaseModel):
    """Indexing outcome, whole-document ID, and passage count."""

    status: Literal["indexed", "duplicate"]
    document_id: str
    chunks: int


class Ingestion:
    def __init__(
        self, store: EvidenceStore, embedder: Embedder, settings: RagSettings
    ) -> None:
        """Set up the document indexing service with shared dependencies.

        Args:
            store: Qdrant collection operations.
            embedder: Tokenizer and vector encoder.
            settings: Chunking and vector settings.
        """
        # The write lock covers duplicate checks and writes through this service
        # instance.
        self._store = store
        self._embedder = embedder
        self._settings = settings
        self._write_lock = asyncio.Lock()

    async def ingest(
        self, document: Document, corpus: Corpus = Corpus.EVIDENCE
    ) -> IngestResult:
        """Check an incoming document for duplication and index it when needed.

        Args:
            document: Source text and metadata to index.
            corpus: Destination collection. Ledger documents require a debate ID.

        Returns:
            An IngestResult with status, document ID, and chunk count.
        """
        # Validate the ledger scope before computing fingerprints or writing any points.
        if corpus is Corpus.LEDGER and not document.debate_id:
            raise ValueError("Ledger ingestion requires a debate_id")
        text = normalize_text(document.text)
        if not text:
            raise ValueError("Document contains no text after normalization")
        key = _dedup_key(corpus, document)
        digest = sha256(text.encode()).hexdigest()
        document_id = str(uuid5(NAMESPACE_URL, f"{key}:{digest}"))
        # A worker computes the signature while the event loop can run other tasks.
        signature = await asyncio.to_thread(fingerprint, text)
        bands = _bands(signature)
        async with self._write_lock:
            await self._store.ready(corpus, create=True)
            candidates = self._store.duplicate_candidates(corpus, key, bands)
            # Close the async generator even when a confirmed duplicate returns early.
            async with aclosing(candidates) as matches:
                async for point in matches:
                    payload = point.payload or {}
                    other_id = payload.get("document_id")
                    other_signature = payload.get("minhash")
                    count = payload.get("chunk_count")
                    if (
                        isinstance(other_id, str)
                        and isinstance(count, int)
                        and isinstance(other_signature, list)
                        and len(other_signature) == MINHASH_SIZE
                        # Compare the stable ID first, then estimate wording overlap.
                        and (
                            other_id == document_id
                            or sum(
                                a == b
                                for a, b in zip(signature, other_signature, strict=True)
                            )
                            / MINHASH_SIZE
                            >= NEAR_DUPLICATE_THRESHOLD
                        )
                        # Count passages only after the similarity check passes.
                        and await self._store.chunk_count(corpus, other_id) == count
                    ):
                        return IngestResult(
                            status="duplicate", document_id=other_id, chunks=count
                        )
            # Only build passage vectors after ruling out complete duplicates.
            points = await asyncio.to_thread(
                self._points, document, text, document_id, key, signature, bands
            )
            await self._store.upsert(corpus, document_id, points)
        return IngestResult(
            status="indexed", document_id=document_id, chunks=len(points)
        )

    def _points(
        self,
        document: Document,
        text: str,
        document_id: str,
        key: str,
        signature: list[int],
        bands: list[str],
    ) -> list[models.PointStruct]:
        """Convert one normalized document into Qdrant passage points.

        Args:
            document: Source metadata and optional contextual fields.
            text: Normalized full text used for character offsets.
            document_id: Stable identifier for the whole document.
            key: Deduplication scope key.
            signature: Full document MinHash signature.
            bands: Candidate lookup keys derived from the signature.

        Returns:
            Passage points with stable IDs, vectors, and source payloads.
        """
        # Compute chunk boundaries before adding any context used for indexing.
        settings = self._settings
        spans = chunk_spans(
            text, settings.chunker, self._embedder, settings.semantic_threshold
        )
        chunks = []
        metadata = SourceMetadata.model_validate(document.model_dump()).model_dump()
        for left, right in spans:
            raw = text[left:right]
            passage = raw.strip()
            if not passage:
                continue
            # Adjust the source offsets for whitespace removed from the slice.
            start = left + len(raw) - len(raw.lstrip())
            end = start + len(passage)
            chunks.append(
                Chunk(
                    **metadata,
                    point_id=str(uuid5(NAMESPACE_URL, f"{document_id}:{start}:{end}")),
                    document_id=document_id,
                    chunk_index=len(chunks),
                    text=passage,
                    start=start,
                    end=end,
                )
            )
        if not chunks:
            raise ValueError("Document could not be split into passages")

        header_items = []
        if settings.chunker is Chunking.CONTEXTUAL:
            header_items.extend(
                (
                    document.title,
                    document.published_at.date().isoformat()
                    if document.published_at
                    else "",
                    document.motion or "",
                )
            )
        if document.claim:
            header_items.append(document.claim)
        header = " · ".join(item for item in header_items if item)
        texts = [
            f"{header[:CONTEXT_HEADER_LIMIT]}\n\n{chunk.text}" if header else chunk.text
            for chunk in chunks
        ]
        # Encode the header with the passage while keeping the source payload intact.
        vectors = self._embedder.encode(texts)
        points = []
        for chunk, embedded, indexed_text in zip(chunks, vectors, texts, strict=True):
            sparse = bm25_vector(
                indexed_text, settings.bm25_average_length, query=False
            )
            vector: dict[str, models.Vector] = {DENSE: embedded.dense}
            if embedded.sparse.indices:
                vector[SPARSE] = embedded.sparse
            if sparse.indices:
                vector[BM25] = sparse
            payload = chunk.model_dump(mode="json", exclude_none=True)
            # Keep the whole-document signature and expected count on one point.
            if chunk.chunk_index == 0:
                payload.update(
                    dedup_key=key,
                    minhash=signature,
                    minhash_bands=bands,
                    chunk_count=len(chunks),
                )
            points.append(
                models.PointStruct(id=chunk.point_id, vector=vector, payload=payload)
            )
        return points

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

from arena.rag.chunking import chunk_spans
from arena.rag.embeddings import WORD, Embedder, bm25_vector
from arena.rag.models import Chunk, Chunking, Corpus, Document, SourceMetadata
from arena.rag.settings import RagSettings
from arena.rag.store import BM25, DENSE, SPARSE, EvidenceStore

MINHASH_PRIME = (1 << 61) - 1
MINHASH_SIZE = 64
BAND_SIZE = 4
NEAR_DUPLICATE_THRESHOLD = 0.85
SPACE = re.compile(r"\s+")


def _permutations() -> tuple[tuple[int, int], ...]:
    random = Random(42)
    return tuple(
        (random.randrange(1, MINHASH_PRIME), random.randrange(MINHASH_PRIME))
        for _ in range(MINHASH_SIZE)
    )


PERMUTATIONS = _permutations()


def normalize_text(text: str) -> str:
    return SPACE.sub(" ", unicodedata.normalize("NFC", text)).strip()


def fingerprint(text: str) -> list[int]:
    terms = WORD.findall(text.casefold())
    shingles = (
        {" ".join(terms[n : n + 4]) for n in range(max(1, len(terms) - 3))}
        if terms
        else {text}
    )
    hashes = [
        int.from_bytes(blake2b(shingle.encode(), digest_size=8).digest(), "big")
        % MINHASH_PRIME
        for shingle in shingles
    ]
    return [
        min((a * digest + b) % MINHASH_PRIME for digest in hashes)
        for a, b in PERMUTATIONS
    ]


def _bands(signature: list[int]) -> list[str]:
    return [
        f"{start}:" + ".".join(map(str, signature[start : start + BAND_SIZE]))
        for start in range(0, len(signature), BAND_SIZE)
    ]


def _dedup_key(corpus: Corpus, document: Document) -> str:
    scope = [document.motion, document.domain]
    if corpus is Corpus.FACTCHECKS:
        scope.extend((document.claim, document.verdict))
    elif corpus is Corpus.LEDGER:
        scope.extend(
            (document.debate_id, document.url, document.claim, document.verdict)
        )
    return sha256(json.dumps(scope, ensure_ascii=False).encode()).hexdigest()


class IngestResult(BaseModel):
    status: Literal["indexed", "duplicate"]
    document_id: str
    chunks: int


class Ingestion:
    def __init__(
        self, store: EvidenceStore, embedder: Embedder, settings: RagSettings
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._settings = settings
        self._write_lock = asyncio.Lock()

    async def ingest(
        self, document: Document, corpus: Corpus = Corpus.EVIDENCE
    ) -> IngestResult:
        if corpus is Corpus.LEDGER and not document.debate_id:
            raise ValueError("Ledger ingestion requires a debate_id")
        text = normalize_text(document.text)
        if not text:
            raise ValueError("Document contains no text after normalization")
        key = _dedup_key(corpus, document)
        digest = sha256(text.encode()).hexdigest()
        document_id = str(uuid5(NAMESPACE_URL, f"{key}:{digest}"))
        signature = await asyncio.to_thread(fingerprint, text)
        bands = _bands(signature)
        async with self._write_lock:
            await self._store.ready(corpus, create=True)
            candidates = self._store.duplicate_candidates(corpus, key, bands)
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
                        and (
                            other_id == document_id
                            or sum(
                                a == b
                                for a, b in zip(signature, other_signature, strict=True)
                            )
                            / MINHASH_SIZE
                            >= NEAR_DUPLICATE_THRESHOLD
                        )
                        and await self._store.chunk_count(corpus, other_id) == count
                    ):
                        return IngestResult(
                            status="duplicate", document_id=other_id, chunks=count
                        )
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
            f"{header[:1000]}\n\n{chunk.text}" if header else chunk.text
            for chunk in chunks
        ]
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

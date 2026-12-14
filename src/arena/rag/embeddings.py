import re
from collections import Counter, OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import blake2s
from importlib import import_module
from math import isfinite
from threading import RLock
from typing import Any, Protocol

from qdrant_client import models

from arena.rag.settings import RagSettings
from arena.rag.store import VECTOR_SIZE

BGE_MODEL = "BAAI/bge-m3"
QWEN_MODEL = "Qwen/Qwen3-Embedding-0.6B"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
MAX_MODEL_TOKENS = 2048
WORD = re.compile(r"[^\W_]+(?:[.,][0-9]+)?%?", re.UNICODE)


@dataclass(frozen=True)
class Embedding:
    dense: list[float]
    sparse: models.SparseVector


class Embedder(Protocol):
    def token_offsets(self, text: str) -> Sequence[tuple[int, int]]: ...

    def encode(
        self, texts: Sequence[str], *, query: bool = False
    ) -> list[Embedding]: ...


class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


def _library(package: str) -> Any:
    try:
        return import_module(package)
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "The local RAG models need the dependencies in requirements-rag.txt."
        ) from error


def sparse_vector(weights: dict[int, float]) -> models.SparseVector:
    keys = sorted(weights)
    return models.SparseVector(indices=keys, values=[weights[key] for key in keys])


def bm25_vector(text: str, average_length: int, *, query: bool) -> models.SparseVector:
    """Encode the term-frequency component. Qdrant applies corpus IDF at query time."""
    terms = WORD.findall(text.casefold())
    counts = Counter(
        int.from_bytes(blake2s(term.encode(), digest_size=4).digest(), "big")
        for term in terms
    )
    k1, b = 1.2, 0.75
    length_factor = k1 * (1 - b + b * len(terms) / average_length)
    return sparse_vector(
        {
            term: 1.0 if query else count * (k1 + 1) / (count + length_factor)
            for term, count in counts.items()
        }
    )


class LocalEmbedder:
    """Lazily load local models and cache query/document embeddings separately."""

    def __init__(self, settings: RagSettings) -> None:
        self._settings = settings
        self._lock = RLock()
        self._cache: OrderedDict[tuple[bool, str], Embedding] = OrderedDict()
        self._tokenizer: Any = None
        self._bge: Any = None
        self._qwen: Any = None

    def token_offsets(self, text: str) -> list[tuple[int, int]]:
        with self._lock:
            if self._tokenizer is None:
                model = (
                    BGE_MODEL
                    if self._settings.embedding_model == "bge-m3"
                    else (QWEN_MODEL)
                )
                self._tokenizer = _library(
                    "transformers"
                ).AutoTokenizer.from_pretrained(model, use_fast=True)
            offsets = self._tokenizer(
                text,
                return_offsets_mapping=True,
                add_special_tokens=False,
                truncation=False,
                verbose=False,
            )["offset_mapping"]
            return [(start, end) for start, end in offsets if end > start]

    def encode(self, texts: Sequence[str], *, query: bool = False) -> list[Embedding]:
        keys = [(query, text) for text in texts]
        with self._lock:
            missing = list(dict.fromkeys(key for key in keys if key not in self._cache))
            fresh = dict(
                zip(
                    missing,
                    self._encode([text for _, text in missing], query=query)
                    if missing
                    else [],
                    strict=True,
                )
            )
            output = []
            for key in keys:
                vector = self._cache.get(key) or fresh[key]
                self._cache[key] = vector
                self._cache.move_to_end(key)
                output.append(vector)
            while len(self._cache) > self._settings.embedding_cache_size:
                self._cache.popitem(last=False)
            return output

    def _encode(self, texts: list[str], *, query: bool) -> list[Embedding]:
        settings = self._settings
        if self._bge is None:
            self._bge = _library("FlagEmbedding").BGEM3FlagModel(
                BGE_MODEL, use_fp16=False, devices=settings.device
            )
        bge_dense = settings.embedding_model == "bge-m3"
        result = self._bge.encode(
            texts,
            batch_size=settings.model_batch_size,
            max_length=MAX_MODEL_TOKENS,
            return_dense=bge_dense,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        if bge_dense:
            dense_rows = result["dense_vecs"]
        else:
            if self._qwen is None:
                self._qwen = _library("sentence_transformers").SentenceTransformer(
                    QWEN_MODEL, device=settings.device
                )
                self._qwen.max_seq_length = MAX_MODEL_TOKENS
            dense_rows = self._qwen.encode(
                texts,
                prompt_name="query" if query else None,
                batch_size=settings.model_batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        vectors = []
        for row, weights in zip(dense_rows, result["lexical_weights"], strict=True):
            dense = list(map(float, row))
            sparse = {int(key): float(value) for key, value in weights.items()}
            if len(dense) != VECTOR_SIZE or not all(map(isfinite, dense)):
                raise ValueError(
                    f"{settings.embedding_model} returned an invalid dense vector"
                )
            if not all(map(isfinite, sparse.values())):
                raise ValueError(f"{BGE_MODEL} returned invalid sparse weights")
            vectors.append(Embedding(dense, sparse_vector(sparse)))
        return vectors


class LocalReranker:
    def __init__(self, settings: RagSettings) -> None:
        self._settings = settings
        self._lock = RLock()
        self._model: Any = None

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        with self._lock:
            if self._model is None:
                self._model = _library("FlagEmbedding").FlagReranker(
                    RERANKER_MODEL, devices=self._settings.device, use_fp16=False
                )
            scores = self._model.compute_score(
                [[query, passage] for passage in passages],
                batch_size=self._settings.model_batch_size,
                max_length=MAX_MODEL_TOKENS,
                normalize=True,
            )
        output = (
            [float(scores)]
            if isinstance(scores, int | float)
            else list(map(float, scores))
        )
        if len(output) != len(passages) or not all(map(isfinite, output)):
            raise ValueError(f"{RERANKER_MODEL} returned invalid relevance scores")
        return output

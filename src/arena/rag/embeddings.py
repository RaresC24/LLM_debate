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

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException

from .constants import (
    BGE_MODEL,
    BM25_B,
    BM25_K1,
    MAX_MODEL_TOKENS,
    QWEN_MODEL,
    RERANKER_MODEL,
    VECTOR_SIZE,
)
from .settings import RagSettings

WORD = re.compile(r"[^\W_]+(?:[.,][0-9]+)?%?", re.UNICODE)


@dataclass(frozen=True)
class Embedding:
    """A dense vector and learned sparse vector for the same text."""

    dense: list[float]
    sparse: models.SparseVector


class Embedder(Protocol):
    def token_offsets(self, text: str) -> Sequence[tuple[int, int]]:
        """Describe how to get character spans from an embedder's tokenizer.

        Args:
            text: The string to tokenize.

        Returns:
            Ordered half-open character spans for the tokens.
        """
        # Implementations expose offsets so chunking can preserve source positions.
        ...

    def encode(self, texts: Sequence[str], *, query: bool = False) -> list[Embedding]:
        """Describe how an embedder converts a batch of strings to vectors.

        Args:
            texts: Texts to encode, in caller order.
            query: Whether texts should receive query-specific encoding.

        Returns:
            One embedding per input, in the same order.
        """
        # Both ingestion and retrieval use this interface with different query modes.
        ...


class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Describe how to score a query against a batch of passages.

        Args:
            query: Search text to pair with each passage.
            passages: Candidate texts in caller order.

        Returns:
            One relevance score per passage, in the same order.
        """
        # The caller needs positional alignment to attach each score to its passage.
        ...


def _library(package: str) -> Any:
    """Load an optional model library at the point it is needed.

    Args:
        package: Python module name to import.

    Returns:
        The imported module. A missing dependency becomes an app error.
    """
    # Delaying imports keeps model libraries out of startup and BM25-only searches.
    try:
        return import_module(package)
    except ModuleNotFoundError as error:
        raise AppException(
            AppErrorCode.RAG_MODEL_UNAVAILABLE,
            [{"package": package, "install": "uv sync --locked --extra rag"}],
        ) from error


def sparse_vector(weights: dict[int, float]) -> models.SparseVector:
    """Pack feature weights into Qdrant's sparse vector format.

    Args:
        weights: Mapping from integer feature ID to numeric weight.

    Returns:
        A SparseVector with parallel ID and weight lists.
    """
    # Read values in the same sorted order as the IDs to preserve each pair.
    keys = sorted(weights)
    return models.SparseVector(indices=keys, values=[weights[key] for key in keys])


def bm25_vector(text: str, average_length: int, *, query: bool) -> models.SparseVector:
    """Build the term-frequency component of BM25 as a sparse vector.

    Args:
        text: Passage or query text to tokenize.
        average_length: Configured reference number of terms in a passage.
        query: Use unit weights for a query and length-adjusted weights otherwise.

    Returns:
        A sparse vector keyed by hashed terms. Qdrant applies IDF at query time.
    """
    # Case folding lets terms such as "Solar" and "solar" share an ID.
    terms = WORD.findall(text.casefold())
    # Hash each term to the same integer in both the passage and query.
    counts = Counter(
        int.from_bytes(blake2s(term.encode(), digest_size=4).digest(), "big")
        for term in terms
    )
    k1, b = BM25_K1, BM25_B
    # A longer passage gets a larger denominator for the same term count.
    length_factor = k1 * (1 - b + b * len(terms) / average_length)
    # A query assigns 1 per distinct term. The passage formula gives diminishing
    # returns for repeated terms. Qdrant adds the rarity weight at search time.
    return sparse_vector(
        {
            term: 1.0 if query else count * (k1 + 1) / (count + length_factor)
            for term, count in counts.items()
        }
    )


class LocalEmbedder:
    """Lazily load local models and cache query/document embeddings separately."""

    def __init__(self, settings: RagSettings) -> None:
        """Set up the embedder with empty model and cache state.

        Args:
            settings: Model profile, device, batch size, and cache capacity.
        """
        # Keep model slots empty until a caller needs tokenization or embeddings.
        self._settings = settings
        self._lock = RLock()
        self._cache: OrderedDict[tuple[bool, str], Embedding] = OrderedDict()
        self._tokenizer: Any = None
        self._bge: Any = None
        self._qwen: Any = None

    def token_offsets(self, text: str) -> list[tuple[int, int]]:
        """Map model tokens back to positions within the input string.

        Args:
            text: Input string to tokenize without truncation.

        Returns:
            A list of half-open character spans for tokens that cover text.
        """
        # Guard lazy tokenizer creation with the same lock used for model access.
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
            # Chunking needs offsets across the whole string. Special tokens
            # have no source text, and truncation would hide the end of long inputs.
            offsets = self._tokenizer(
                text,
                return_offsets_mapping=True,
                add_special_tokens=False,
                truncation=False,
                verbose=False,
            )["offset_mapping"]
            return [(start, end) for start, end in offsets if end > start]

    def encode(self, texts: Sequence[str], *, query: bool = False) -> list[Embedding]:
        """Embed a batch while reusing recently computed results.

        Args:
            texts: Input strings in the desired output order.
            query: Whether to use query-specific encoding.

        Returns:
            One dense and sparse embedding pair per input string.
        """
        # A query and a passage with identical text may use different prompts.
        keys = [(query, text) for text in texts]
        with self._lock:
            missing = list(dict.fromkeys(key for key in keys if key not in self._cache))
            # Batch unique cache misses, then reconstruct the original request order.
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
            # Walk the original keys, including repeats, to return an embedding
            # for every input and mark each used cache entry as most recent.
            for key in keys:
                vector = self._cache.get(key) or fresh[key]
                self._cache[key] = vector
                self._cache.move_to_end(key)
                output.append(vector)
            # Old entries are at the front. Drop them until the cache fits its limit.
            while len(self._cache) > self._settings.embedding_cache_size:
                self._cache.popitem(last=False)
            return output

    def _encode(self, texts: list[str], *, query: bool) -> list[Embedding]:
        """Run the configured models and validate their vector outputs.

        Args:
            texts: Uncached strings to encode together.
            query: Selects Qwen's query prompt when that dense model is active.

        Returns:
            Validated dense and learned sparse vectors in input order.
        """
        # BGE supplies sparse weights even when Qwen supplies the dense vector.
        settings = self._settings
        if self._bge is None:
            self._bge = _library("FlagEmbedding").BGEM3FlagModel(
                BGE_MODEL, use_fp16=False, devices=settings.device
            )
        bge_dense = settings.embedding_model == "bge-m3"
        # Both profiles need BGE's sparse weights. Only the BGE profile requests
        # dense vectors from this call, and neither profile uses ColBERT vectors.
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
            # Qwen applies its query prompt only in query mode. Indexed passages
            # and generated HyDE passages use document mode.
            dense_rows = self._qwen.encode(
                texts,
                prompt_name="query" if query else None,
                batch_size=settings.model_batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        vectors = []
        for row, weights in zip(dense_rows, result["lexical_weights"], strict=True):
            # Convert model outputs to Python scalars and validate them before
            # handing them to Qdrant. Dense vectors must match the collection size.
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
        """Set up a reranker whose model loads on first use.

        Args:
            settings: Runtime device and model batch settings.
        """
        # Create the lock before any worker thread can load or call the model.
        self._settings = settings
        self._lock = RLock()
        self._model: Any = None

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Score each query and passage together with the cross encoder.

        Args:
            query: Original search query to pair with each passage.
            passages: Candidate texts in input order.

        Returns:
            Finite sigmoid-normalized scores in passage order.
        """
        # Skip model loading and inference when there are no pairs to score.
        if not passages:
            return []
        with self._lock:
            if self._model is None:
                self._model = _library("FlagEmbedding").FlagReranker(
                    RERANKER_MODEL, devices=self._settings.device, use_fp16=False
                )
            # The model reads each query and passage together to get a raw score.
            # normalize=True applies a sigmoid to each score separately.
            scores = self._model.compute_score(
                [[query, passage] for passage in passages],
                batch_size=self._settings.model_batch_size,
                max_length=MAX_MODEL_TOKENS,
                normalize=True,
            )
        # A single pair can produce a scalar. The caller always expects a list.
        output = (
            [float(scores)]
            if isinstance(scores, int | float)
            else list(map(float, scores))
        )
        if len(output) != len(passages) or not all(map(isfinite, output)):
            raise ValueError(f"{RERANKER_MODEL} returned invalid relevance scores")
        return output

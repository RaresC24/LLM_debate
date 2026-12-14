from typing import Literal

from pydantic import BaseModel, Field

from .constants import (
    DEFAULT_BM25_AVERAGE_LENGTH,
    DEFAULT_CORRECTIVE_THRESHOLD,
    DEFAULT_EMBEDDING_CACHE_SIZE,
    DEFAULT_HYDE_MODEL,
    DEFAULT_MODEL_BATCH_SIZE,
    DEFAULT_SEMANTIC_THRESHOLD,
    HNSW_EF,
    HNSW_EF_CONSTRUCT,
    HNSW_M,
)
from .models import Chunking


class RagSettings(BaseModel):
    """Validated model, indexing, and search settings for RAG."""

    embedding_model: Literal["bge-m3", "qwen3-embedding-0.6b"] = "bge-m3"
    chunker: Chunking = Chunking.SENTENCE_WINDOW
    index_prefix: str = Field(default="", pattern=r"^[a-z0-9_-]{0,40}$")
    device: str | None = None
    model_batch_size: int = Field(default=DEFAULT_MODEL_BATCH_SIZE, ge=1, le=128)
    embedding_cache_size: int = Field(default=DEFAULT_EMBEDDING_CACHE_SIZE, ge=0)
    semantic_threshold: float = Field(default=DEFAULT_SEMANTIC_THRESHOLD, ge=-1, le=1)
    corrective_threshold: float = Field(
        default=DEFAULT_CORRECTIVE_THRESHOLD, ge=0, le=1
    )
    hnsw_m: int = Field(default=HNSW_M, ge=4, le=64)
    hnsw_ef_construct: int = Field(default=HNSW_EF_CONSTRUCT, ge=16, le=1024)
    hnsw_ef: int = Field(default=HNSW_EF, ge=16, le=1024)
    bm25_average_length: int = Field(default=DEFAULT_BM25_AVERAGE_LENGTH, gt=0)
    hyde_model: str = DEFAULT_HYDE_MODEL

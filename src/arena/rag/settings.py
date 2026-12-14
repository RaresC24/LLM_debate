from typing import Literal

from pydantic import BaseModel, Field

from arena.rag.models import Chunking


class RagSettings(BaseModel):
    embedding_model: Literal["bge-m3", "qwen3-embedding-0.6b"] = "bge-m3"
    chunker: Chunking = Chunking.SENTENCE_WINDOW
    index_prefix: str = Field(default="", pattern=r"^[a-z0-9_-]{0,40}$")
    device: str | None = None
    model_batch_size: int = Field(default=8, ge=1, le=128)
    embedding_cache_size: int = Field(default=2048, ge=0)
    semantic_threshold: float = Field(default=0.65, ge=-1, le=1)
    corrective_threshold: float = Field(default=0.5, ge=0, le=1)
    hnsw_m: int = Field(default=16, ge=4, le=64)
    hnsw_ef_construct: int = Field(default=128, ge=16, le=1024)
    hnsw_ef: int = Field(default=96, ge=16, le=1024)
    bm25_average_length: int = Field(default=256, gt=0)
    hyde_model: str = "qwen3:4b"

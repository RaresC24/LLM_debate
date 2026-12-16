from pydantic import BaseModel, Field

from arena.rag.models import Method
from arena.verifier.tools import MAX_TOOL_CALLS


class VerifierSettings(BaseModel):
    """Verifier C: the model it asks, and how hard it may look for each claim."""

    model: str = Field(
        default="qwen3:8b",
        min_length=1,
        description="Model the verifier asks, as the model server names it",
    )
    think: bool = Field(
        default=False,
        description="Let the model reason before it answers: slower, and Qwen3 only",
    )
    max_tool_calls: int = Field(
        default=MAX_TOOL_CALLS, ge=1, le=32, description="Tool calls per claim"
    )
    samples: int = Field(
        default=3, ge=1, le=9, description="Verdict samples to vote on; 1 = no vote"
    )
    retrieval_method: Method = Field(
        default=Method.RERANK,
        description="P2's retriever behind retrieve_evidence: r3 is hybrid + rerank",
    )

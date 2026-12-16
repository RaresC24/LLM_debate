from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class SpanKind(StrEnum):
    """What a span measured."""

    TOOL = "tool"
    RESOURCE = "resource"
    LLM = "llm"


class SpanStatus(StrEnum):
    """How the measured call ended."""

    OK = "ok"
    ERROR = "error"


class SpanModel(BaseModel):
    """One measured call, as one line of a JSONL trace file."""

    model_config = ConfigDict(frozen=True)

    kind: SpanKind = Field(description="Tool call, resource read or model call")
    name: str = Field(description="Tool, resource or model name")
    started_at: datetime = Field(description="When the call started, in UTC")
    duration_ms: float = Field(ge=0, description="How long it took")
    status: SpanStatus = Field(description="How it ended")
    error_code: str | None = Field(default=None, description="Error code name, if any")
    trace_id: str | None = Field(default=None, description="Command or debate trace id")
    role: str | None = Field(default=None, description="Caller's role, for tools")
    debate_id: str | None = Field(default=None, description="Debate, when known")
    prompt_tokens: int = Field(default=0, ge=0, description="Tokens sent to the model")
    completion_tokens: int = Field(
        default=0, ge=0, description="Tokens the model answered with"
    )


class TelemetryRowModel(BaseModel):
    """Totals of one tool, resource or model over the traces read."""

    model_config = ConfigDict(frozen=True)

    kind: SpanKind = Field(description="What was measured")
    name: str = Field(description="Tool, resource or model name")
    calls: int = Field(description="Number of calls")
    errors: int = Field(description="Calls that ended in an error")
    mean_ms: float = Field(description="Mean duration")
    p50_ms: float = Field(description="Median duration")
    p95_ms: float = Field(description="95th-percentile duration")
    prompt_tokens: int = Field(description="Tokens sent, in total")
    completion_tokens: int = Field(description="Tokens answered, in total")


class DebateTelemetryModel(BaseModel):
    """The verifier's work in one debate."""

    model_config = ConfigDict(frozen=True)

    debate_id: str = Field(description="Id of the debate")
    verifier_tool_calls: int = Field(
        description="Verifier tool calls, ledger writes and health checks left out"
    )
    claims_recorded: int = Field(description="Claims added to the ledger")
    tool_calls_per_claim: float | None = Field(
        description="Verifier tool calls per recorded claim (an E4 metric); None "
        "when no claim was recorded"
    )


class TelemetryReportModel(BaseModel):
    """Latency, errors, tokens and cost over a set of traces."""

    model_config = ConfigDict(frozen=True)

    span_count: int = Field(description="Spans read")
    skipped_lines: int = Field(description="Lines that weren't valid spans")
    error_count: int = Field(description="Spans that ended in an error")
    prompt_tokens: int = Field(description="Tokens sent to models")
    completion_tokens: int = Field(description="Tokens models answered with")
    estimated_cost: float = Field(
        description="Tokens times TELEMETRY__COST_PER_1K_TOKENS; 0 for local models"
    )
    rows: list[TelemetryRowModel] = Field(description="One row per name, by kind")
    debates: list[DebateTelemetryModel] = Field(description="One row per debate")

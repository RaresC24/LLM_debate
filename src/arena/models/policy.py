from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class AgentRole(StrEnum):
    """Who is calling the debate tools; each role has its own allowlist."""

    DEBATER = "debater"
    VERIFIER = "verifier"
    JUDGE = "judge"


class AuditOutcome(StrEnum):
    """How an audited tool call ended."""

    ALLOWED = "allowed"
    REFUSED = "refused"
    FAILED = "failed"


class AuditEntryModel(BaseModel):
    """One line of the audit log: a write, or a call the policy refused."""

    model_config = ConfigDict(frozen=True)

    role: AgentRole | None = Field(description="Role of the caller; None when unknown")
    tool: str = Field(description="Tool that was called")
    scope: str | None = Field(
        description="What the write targets, e.g. 'debate-1/t1-c1'; None for reads"
    )
    outcome: AuditOutcome = Field(description="How the call ended")
    error_code: str | None = Field(description="Error code name when it didn't succeed")
    arguments: dict[str, Any] = Field(
        description="Arguments of the call, without the write token"
    )
    created_at: datetime = Field(description="When the call was made")

from __future__ import annotations

import logging
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from arena.verifier.claims import MAX_CLAIMS, ClaimExtractor, RawClaim, select_claims
from arena.verifier.llm import ChatBackend, StructuredModel, StructuredOutputError
from arena.verifier.models import Claim, Turn

log = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).parent / "prompts" / "extract_claims_v1.md"


class ExtractionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claims: list[RawClaim] = Field(max_length=8)


class LLMClaimExtractor:
    def __init__(
        self,
        backend: ChatBackend,
        max_claims: int = MAX_CLAIMS,
        think: bool = False,
        fallback: ClaimExtractor | None = None,
        max_retries: int = 2,
        prompt: str | None = None,
    ):
        self.model = StructuredModel(backend, ExtractionOutput, max_retries=max_retries)
        self.max_claims = max_claims
        self.think = think
        self.fallback = fallback
        self.system_prompt = prompt or PROMPT_PATH.read_text(encoding="utf-8")
        self.used_fallback = False

    def messages(self, turn: Turn) -> list[dict[str, str]]:
        user = f'Turn ({turn.side.value}): "{turn.text}"'
        if not self.think:
            user += "\n/no_think"
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user},
        ]

    async def extract(self, turn: Turn) -> list[Claim]:
        self.used_fallback = False
        if not turn.text.strip():
            return []
        try:
            out = await self.model.generate(self.messages(turn), think=self.think)
        except StructuredOutputError:
            if self.fallback is None:
                raise
            log.warning(
                "claim extraction failed for %s; using the fallback", turn.turn_id
            )
            self.used_fallback = True
            return (await self.fallback.extract(turn))[: self.max_claims]
        return select_claims(out.claims, turn, self.max_claims)

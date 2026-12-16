from typing import Annotated

from mcp.server.mcpserver import Context
from pydantic import Field

from arena.app_context import AppContext
from arena.models.ledger import (
    DebateSide,
    LedgerAddRequestModel,
    LedgerEntryModel,
    LedgerStatus,
    LedgerUpdateRequestModel,
    VerdictModel,
)

MAX_RESULTS_LIMIT = 10
DebateId = Annotated[str, Field(min_length=1, description="Id of the debate")]
ClaimId = Annotated[str, Field(min_length=1, description="Id of the claim")]
IdempotencyKey = Annotated[
    str,
    Field(
        min_length=8,
        description="A unique key for this write; send the same key when retrying it",
    ),
]

WriteToken = Annotated[
    str,
    Field(description="Token the orchestrator signed for exactly this write"),
]


async def ledger_lookup(
    debate_id: DebateId,
    claim: Annotated[str, Field(min_length=3, description="The claim to look for")],
    context: Context[AppContext],
    max_results: Annotated[
        int, Field(ge=1, le=MAX_RESULTS_LIMIT, description="Most entries to return")
    ] = 3,
) -> list[LedgerEntryModel]:
    """
    Check whether this claim was already checked in this debate. Call it before
    searching: a recorded verdict can be reused.

    Returns the matching entries, closest first, each with its verdict and status;
    an empty list means the claim is new.
    """
    ledger_service = context.request_context.lifespan_context.build_ledger_service()
    return await ledger_service.lookup(debate_id, claim, max_results)


async def ledger_add(
    debate_id: DebateId,
    claim_id: ClaimId,
    turn_id: Annotated[str, Field(min_length=1, description="Turn of the claim")],
    speaker: Annotated[DebateSide, Field(description="Side that made the claim")],
    claim_text: Annotated[str, Field(min_length=1, description="The claim")],
    verdict: Annotated[VerdictModel, Field(description="Your verdict on the claim")],
    idempotency_key: IdempotencyKey,
    context: Context[AppContext],
    write_token: WriteToken = "",
) -> LedgerEntryModel:
    """
    Record your verdict on a claim checked for the first time.

    Every quote must be word for word from a passage or page you retrieved or
    fetched with this debate_id. Fails when the claim is already recorded: use
    ledger_update to change it.
    """
    lifespan_context = context.request_context.lifespan_context
    lifespan_context.source_log.check_quotes(debate_id, verdict.quotes, verdict.urls)
    ledger_service = lifespan_context.build_ledger_service()
    return await ledger_service.add(
        LedgerAddRequestModel(
            debate_id=debate_id,
            claim_id=claim_id,
            turn_id=turn_id,
            speaker=speaker,
            claim_text=claim_text,
            verdict=verdict,
            idempotency_key=idempotency_key,
        )
    )


async def ledger_update(
    debate_id: DebateId,
    claim_id: ClaimId,
    reason: Annotated[str, Field(min_length=1, description="Why the entry changes")],
    idempotency_key: IdempotencyKey,
    context: Context[AppContext],
    verdict: Annotated[
        VerdictModel | None,
        Field(description="The new verdict; leave out to keep the current one"),
    ] = None,
    status: Annotated[
        LedgerStatus | None,
        Field(description="The new status; leave out to keep the current one"),
    ] = None,
    write_token: WriteToken = "",
) -> LedgerEntryModel:
    """
    Change a recorded claim: a new verdict after a recheck, or a new status when the
    debater retracts it or a defence overturns or upholds it.

    The earlier version stays in the entry's history. A new verdict's quotes must be
    from sources retrieved or fetched with this debate_id.
    """
    lifespan_context = context.request_context.lifespan_context
    if verdict is not None:
        lifespan_context.source_log.check_quotes(
            debate_id, verdict.quotes, verdict.urls
        )
    ledger_service = lifespan_context.build_ledger_service()
    return await ledger_service.update(
        LedgerUpdateRequestModel(
            debate_id=debate_id,
            claim_id=claim_id,
            verdict=verdict,
            status=status,
            reason=reason,
            idempotency_key=idempotency_key,
        )
    )


async def get_ledger(
    debate_id: DebateId,
    context: Context[AppContext],
    with_history: Annotated[
        bool, Field(description="Also return every earlier version of each entry")
    ] = False,
) -> list[LedgerEntryModel]:
    """
    Read every checked claim of this debate, in the order they were first recorded,
    with its current verdict and status.
    """
    ledger_service = context.request_context.lifespan_context.build_ledger_service()
    return await ledger_service.get_ledger(debate_id, with_history)

import pytest
from pydantic import SecretStr

from arena.config.settings import DatabaseSettings
from arena.database.database import Database
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.models.ledger import (
    DebateSide,
    LedgerAddRequestModel,
    LedgerStatus,
    LedgerUpdateRequestModel,
    VerdictLabel,
    VerdictModel,
)
from arena.services.ledger import LedgerService

DEBATE_ID = "debate-1"
REFUTED_VERDICT = VerdictModel(
    label=VerdictLabel.REFUTED_MINOR,
    quotes=["Nuclear power produced about 65% of France's electricity in 2023."],
    urls=["https://example.org/evidence/france-electricity-2023"],
    rationale="The share was about 65%, not 80%.",
    confidence=0.67,
)


def build_add_request(
    claim_id: str = "t1-c1",
    claim_text: str = "France gets 80% of its electricity from nuclear power.",
    idempotency_key: str = "add-t1-c1",
    debate_id: str = DEBATE_ID,
) -> LedgerAddRequestModel:
    return LedgerAddRequestModel(
        debate_id=debate_id,
        claim_id=claim_id,
        turn_id="t1",
        speaker=DebateSide.PRO,
        claim_text=claim_text,
        verdict=REFUTED_VERDICT,
        idempotency_key=idempotency_key,
    )


def build_retract_request(
    idempotency_key: str = "retract-t1-c1", reason: str = "PRO retracted it"
) -> LedgerUpdateRequestModel:
    return LedgerUpdateRequestModel(
        debate_id=DEBATE_ID,
        claim_id="t1-c1",
        status=LedgerStatus.RETRACTED,
        reason=reason,
        idempotency_key=idempotency_key,
    )


class TestLedgerService:
    @pytest.fixture
    def ledger_service(self, migrated_database: Database) -> LedgerService:
        return LedgerService(migrated_database)

    @pytest.mark.asyncio
    async def test_add_records_the_first_verdict(
        self, ledger_service: LedgerService
    ) -> None:
        entry = await ledger_service.add(build_add_request())

        assert entry.claim_id == "t1-c1"
        assert entry.speaker is DebateSide.PRO
        assert entry.status is LedgerStatus.CHECKED
        assert entry.verdict == REFUTED_VERDICT
        assert entry.revision == 1
        assert entry.history is None

    @pytest.mark.asyncio
    async def test_add_retried_with_the_same_key_writes_once(
        self, ledger_service: LedgerService
    ) -> None:
        first_entry = await ledger_service.add(build_add_request())
        retried_entry = await ledger_service.add(build_add_request())
        ledger = await ledger_service.get_ledger(DEBATE_ID, with_history=True)

        assert retried_entry == first_entry
        assert len(ledger) == 1
        assert ledger[0].history is not None
        assert len(ledger[0].history) == 1

    @pytest.mark.asyncio
    async def test_add_refuses_a_key_reused_for_a_different_write(
        self, ledger_service: LedgerService
    ) -> None:
        await ledger_service.add(build_add_request())

        with pytest.raises(AppException) as error:
            await ledger_service.add(
                build_add_request(claim_id="t1-c2", claim_text="Another claim.")
            )

        assert error.value.error_code == AppErrorCode.LEDGER_IDEMPOTENCY_KEY_REUSED

    @pytest.mark.asyncio
    async def test_add_refuses_a_claim_already_recorded(
        self, ledger_service: LedgerService
    ) -> None:
        await ledger_service.add(build_add_request())

        with pytest.raises(AppException) as error:
            await ledger_service.add(build_add_request(idempotency_key="add-again"))

        assert error.value.error_code == AppErrorCode.LEDGER_ENTRY_EXISTS

    @pytest.mark.asyncio
    async def test_update_keeps_the_earlier_version_in_the_history(
        self, ledger_service: LedgerService
    ) -> None:
        await ledger_service.add(build_add_request())

        entry = await ledger_service.update(build_retract_request())
        ledger = await ledger_service.get_ledger(DEBATE_ID, with_history=True)

        assert (entry.status, entry.revision) == (LedgerStatus.RETRACTED, 2)
        assert entry.verdict == REFUTED_VERDICT
        history = ledger[0].history
        assert history is not None
        assert [
            (revision.revision, revision.status, revision.reason)
            for revision in history
        ] == [
            (1, LedgerStatus.CHECKED, "first verdict"),
            (2, LedgerStatus.RETRACTED, "PRO retracted it"),
        ]

    @pytest.mark.asyncio
    async def test_update_can_change_the_verdict_and_the_status_together(
        self, ledger_service: LedgerService
    ) -> None:
        await ledger_service.add(build_add_request())
        supported_verdict = REFUTED_VERDICT.model_copy(
            update={"label": VerdictLabel.SUPPORTED, "rationale": "The source holds."}
        )

        entry = await ledger_service.update(
            LedgerUpdateRequestModel(
                debate_id=DEBATE_ID,
                claim_id="t1-c1",
                verdict=supported_verdict,
                status=LedgerStatus.OVERTURNED,
                reason="the defence cited the grid operator",
                idempotency_key="recheck-t1-c1",
            )
        )

        assert entry.verdict == supported_verdict
        assert entry.status is LedgerStatus.OVERTURNED

    @pytest.mark.asyncio
    async def test_update_retried_with_the_same_key_writes_once(
        self, ledger_service: LedgerService
    ) -> None:
        await ledger_service.add(build_add_request())

        await ledger_service.update(build_retract_request())
        retried_entry = await ledger_service.update(build_retract_request())

        assert retried_entry.revision == 2

    @pytest.mark.asyncio
    async def test_update_refuses_a_key_reused_for_a_different_write(
        self, ledger_service: LedgerService
    ) -> None:
        await ledger_service.add(build_add_request())
        await ledger_service.update(build_retract_request())

        with pytest.raises(AppException) as error:
            await ledger_service.update(build_retract_request(reason="other reason"))

        assert error.value.error_code == AppErrorCode.LEDGER_IDEMPOTENCY_KEY_REUSED

    @pytest.mark.asyncio
    async def test_update_refuses_a_write_that_changes_nothing(
        self, ledger_service: LedgerService
    ) -> None:
        with pytest.raises(AppException) as error:
            await ledger_service.update(
                LedgerUpdateRequestModel(
                    debate_id=DEBATE_ID,
                    claim_id="t1-c1",
                    reason="nothing",
                    idempotency_key="update-nothing",
                )
            )

        assert error.value.error_code == AppErrorCode.LEDGER_UPDATE_EMPTY

    @pytest.mark.asyncio
    async def test_update_raises_not_found_for_an_unknown_claim(
        self, ledger_service: LedgerService
    ) -> None:
        with pytest.raises(AppException) as error:
            await ledger_service.update(build_retract_request())

        assert error.value.error_code == AppErrorCode.LEDGER_ENTRY_NOT_FOUND

    @pytest.mark.asyncio
    async def test_lookup_finds_the_same_claim_reworded_in_the_same_debate_only(
        self, ledger_service: LedgerService
    ) -> None:
        await ledger_service.add(build_add_request())
        await ledger_service.add(
            build_add_request(
                claim_id="t1-c2",
                claim_text="Germany closed its last reactors in 2023.",
                idempotency_key="add-t1-c2",
            )
        )
        await ledger_service.add(
            build_add_request(debate_id="debate-2", idempotency_key="add-d2-t1-c1")
        )

        matches = await ledger_service.lookup(
            DEBATE_ID, "France gets 80% of electricity from nuclear", 3
        )

        assert [(entry.debate_id, entry.claim_id) for entry in matches] == [
            (DEBATE_ID, "t1-c1")
        ]

    @pytest.mark.asyncio
    async def test_lookup_returns_nothing_for_a_new_claim(
        self, ledger_service: LedgerService
    ) -> None:
        await ledger_service.add(build_add_request())

        matches = await ledger_service.lookup(
            DEBATE_ID, "Solar panels got 85% cheaper", 3
        )

        assert matches == []

    @pytest.mark.asyncio
    async def test_get_ledger_lists_entries_in_the_order_first_recorded(
        self, ledger_service: LedgerService
    ) -> None:
        for number in (1, 2, 3):
            await ledger_service.add(
                build_add_request(
                    claim_id=f"t1-c{number}",
                    claim_text=f"Claim number {number}.",
                    idempotency_key=f"add-t1-c{number}",
                )
            )

        ledger = await ledger_service.get_ledger(DEBATE_ID, with_history=False)

        assert [entry.claim_id for entry in ledger] == ["t1-c1", "t1-c2", "t1-c3"]
        assert all(entry.history is None for entry in ledger)

    @pytest.mark.asyncio
    async def test_a_failing_query_raises_database_query_failed(self) -> None:
        # No migrations applied: the ledger tables don't exist.
        database = Database(
            DatabaseSettings(
                connection_string=SecretStr("sqlite+aiosqlite:///:memory:")
            )
        )

        with pytest.raises(AppException) as error:
            await LedgerService(database).get_ledger(DEBATE_ID, with_history=False)

        assert error.value.error_code == AppErrorCode.DATABASE_QUERY_FAILED
        await database.close()

import hashlib
import json
import re
from collections import defaultdict

from pydantic import BaseModel

from arena.database.database import Database
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.models.ledger import (
    DebateSide,
    LedgerAddRequestModel,
    LedgerEntryModel,
    LedgerRevisionModel,
    LedgerStatus,
    LedgerUpdateRequestModel,
    VerdictLabel,
    VerdictModel,
)
from arena.repositories.ledger_repository import LedgerRepository
from arena.schemas.ledger import LedgerEntrySchema, LedgerRevisionSchema

# Share of content words two claims must have in common to count as the same claim.
LEDGER_MATCH_MIN_SIMILARITY = 0.6
LEDGER_FIRST_REVISION_REASON = "first verdict"

_WORD = re.compile(r"[a-z0-9%]+")


def _content_words(words: list[str]) -> set[str]:
    """The words that carry meaning: numbers, and words longer than three letters."""
    return {word for word in words if len(word) > 3 or word[0].isdigit()}


class LedgerService:
    """
    The claim ledger: every checked claim of a debate, its verdict and status, and
    every earlier version. Built per call.
    """

    def __init__(self, database: Database) -> None:
        """
        :param database: Database that holds the ledger tables
        """
        self._database = database

    async def add(self, request: LedgerAddRequestModel) -> LedgerEntryModel:
        """
        Record the first verdict on a claim. Sending the same write again with the
        same idempotency key returns the entry without writing twice.

        :param request: The claim and its verdict
        :return: The entry as it stands now
        :raises AppException: LEDGER_ENTRY_EXISTS when the claim is already
            recorded; LEDGER_IDEMPOTENCY_KEY_REUSED when the key was used for a
            different write; DATABASE_QUERY_FAILED when the database fails
        """
        request_hash = self._hash_request("add", request)
        async with self._database.transactional_scope() as db_session:
            ledger_repository = LedgerRepository(db_session)
            entry = await self._find_replayed_entry(
                ledger_repository, request.idempotency_key, request_hash
            )
            if entry is not None:
                return self._to_entry_model(entry)
            if await ledger_repository.find_entry(request.debate_id, request.claim_id):
                raise AppException(
                    AppErrorCode.LEDGER_ENTRY_EXISTS,
                    details=[
                        {"debate_id": request.debate_id, "claim_id": request.claim_id}
                    ],
                )
            entry = LedgerEntrySchema(
                debate_id=request.debate_id,
                claim_id=request.claim_id,
                turn_id=request.turn_id,
                speaker=request.speaker.value,
                claim_text=request.claim_text,
                status=LedgerStatus.CHECKED.value,
                revision=1,
            )
            self._set_verdict(entry, request.verdict)
            await ledger_repository.save_entry(entry)
            await ledger_repository.add_revision(
                self._build_revision(
                    entry,
                    LEDGER_FIRST_REVISION_REASON,
                    request.idempotency_key,
                    request_hash,
                )
            )
            return self._to_entry_model(entry)

    async def update(self, request: LedgerUpdateRequestModel) -> LedgerEntryModel:
        """
        Change a recorded claim's verdict, status or both, keeping the old version in
        its history. Sending the same write again with the same idempotency key
        returns the entry without writing twice.

        :param request: The claim, what changes and why
        :return: The entry as it stands now
        :raises AppException: LEDGER_UPDATE_EMPTY when nothing would change;
            LEDGER_ENTRY_NOT_FOUND when the claim isn't recorded;
            LEDGER_IDEMPOTENCY_KEY_REUSED when the key was used for a different
            write; DATABASE_QUERY_FAILED when the database fails
        """
        if request.verdict is None and request.status is None:
            raise AppException(AppErrorCode.LEDGER_UPDATE_EMPTY)
        request_hash = self._hash_request("update", request)
        async with self._database.transactional_scope() as db_session:
            ledger_repository = LedgerRepository(db_session)
            entry = await self._find_replayed_entry(
                ledger_repository, request.idempotency_key, request_hash
            )
            if entry is not None:
                return self._to_entry_model(entry)
            entry = await ledger_repository.find_entry(
                request.debate_id, request.claim_id
            )
            if entry is None:
                raise AppException(
                    AppErrorCode.LEDGER_ENTRY_NOT_FOUND,
                    details=[
                        {"debate_id": request.debate_id, "claim_id": request.claim_id}
                    ],
                )
            if request.verdict is not None:
                self._set_verdict(entry, request.verdict)
            if request.status is not None:
                entry.status = request.status.value
            entry.revision += 1
            await ledger_repository.save_entry(entry)
            await ledger_repository.add_revision(
                self._build_revision(
                    entry, request.reason, request.idempotency_key, request_hash
                )
            )
            return self._to_entry_model(entry)

    async def lookup(
        self, debate_id: str, claim_text: str, max_results: int
    ) -> list[LedgerEntryModel]:
        """
        Find the recorded claims of a debate that are the same claim as this one:
        same words, or at least 60% of their content words in common.

        :param debate_id: Debate whose ledger is searched
        :param claim_text: The claim to find
        :param max_results: Most entries to return
        :return: The matching entries, closest first; empty when none matches
        :raises AppException: DATABASE_QUERY_FAILED when the database fails
        """
        async with self._database.transactional_scope() as db_session:
            entries = await LedgerRepository(db_session).list_entries(debate_id)
        scored_entries = [
            (self._similarity(claim_text, entry.claim_text), entry) for entry in entries
        ]
        matches = sorted(
            (
                scored_entry
                for scored_entry in scored_entries
                if scored_entry[0] >= LEDGER_MATCH_MIN_SIMILARITY
            ),
            key=lambda scored_entry: -scored_entry[0],
        )
        return [self._to_entry_model(entry) for _, entry in matches[:max_results]]

    async def get_ledger(
        self, debate_id: str, with_history: bool
    ) -> list[LedgerEntryModel]:
        """
        :param debate_id: Debate whose ledger is read
        :param with_history: Also return every earlier version of each entry
        :return: Every entry of the debate, in the order first recorded
        :raises AppException: DATABASE_QUERY_FAILED when the database fails
        """
        async with self._database.transactional_scope() as db_session:
            ledger_repository = LedgerRepository(db_session)
            entries = await ledger_repository.list_entries(debate_id)
            if not with_history:
                return [self._to_entry_model(entry) for entry in entries]
            revisions = await ledger_repository.list_revisions(
                [entry.id for entry in entries]
            )
        revisions_by_entry_id: dict[int, list[LedgerRevisionModel]] = defaultdict(list)
        for revision in revisions:
            revisions_by_entry_id[revision.entry_id].append(
                self._to_revision_model(revision)
            )
        return [
            self._to_entry_model(entry, revisions_by_entry_id[entry.id])
            for entry in entries
        ]

    @staticmethod
    async def _find_replayed_entry(
        ledger_repository: LedgerRepository, idempotency_key: str, request_hash: str
    ) -> LedgerEntrySchema | None:
        """
        Return the entry an earlier send of this write changed, or None when the key
        is new.

        :raises AppException: LEDGER_IDEMPOTENCY_KEY_REUSED when the key was used for
            a different write
        """
        revision = await ledger_repository.find_revision_by_idempotency_key(
            idempotency_key
        )
        if revision is None:
            return None
        if revision.request_hash != request_hash:
            raise AppException(
                AppErrorCode.LEDGER_IDEMPOTENCY_KEY_REUSED,
                details=[{"idempotency_key": idempotency_key}],
            )
        return await ledger_repository.find_entry_by_id(revision.entry_id)

    @staticmethod
    def _hash_request(operation: str, request: BaseModel) -> str:
        """Fingerprint a write without its key, to tell a retry from a reused key."""
        payload = request.model_dump(mode="json", exclude={"idempotency_key"})
        canonical = json.dumps(
            {"operation": operation, "request": payload}, sort_keys=True
        )
        return hashlib.sha256(canonical.encode()).hexdigest()

    @staticmethod
    def _similarity(first_claim: str, second_claim: str) -> float:
        """1.0 for the same words; otherwise the share of content words in common."""
        first_words = _WORD.findall(first_claim.lower())
        second_words = _WORD.findall(second_claim.lower())
        if first_words == second_words:
            return 1.0
        first_content = _content_words(first_words)
        second_content = _content_words(second_words)
        if not first_content or not second_content:
            return 0.0
        shared = first_content & second_content
        return len(shared) / len(first_content | second_content)

    @staticmethod
    def _set_verdict(entry: LedgerEntrySchema, verdict: VerdictModel) -> None:
        entry.label = verdict.label.value
        entry.quotes = list(verdict.quotes)
        entry.urls = list(verdict.urls)
        entry.rationale = verdict.rationale
        entry.confidence = verdict.confidence

    @staticmethod
    def _build_revision(
        entry: LedgerEntrySchema, reason: str, idempotency_key: str, request_hash: str
    ) -> LedgerRevisionSchema:
        """Copy the entry as it now stands into a new revision row."""
        return LedgerRevisionSchema(
            entry_id=entry.id,
            revision=entry.revision,
            status=entry.status,
            label=entry.label,
            quotes=list(entry.quotes),
            urls=list(entry.urls),
            rationale=entry.rationale,
            confidence=entry.confidence,
            reason=reason,
            idempotency_key=idempotency_key,
            request_hash=request_hash,
        )

    @staticmethod
    def _to_verdict_model(
        row: LedgerEntrySchema | LedgerRevisionSchema,
    ) -> VerdictModel:
        return VerdictModel(
            label=VerdictLabel(row.label),
            quotes=row.quotes,
            urls=row.urls,
            rationale=row.rationale,
            confidence=row.confidence,
        )

    @classmethod
    def _to_revision_model(cls, revision: LedgerRevisionSchema) -> LedgerRevisionModel:
        return LedgerRevisionModel(
            revision=revision.revision,
            status=LedgerStatus(revision.status),
            verdict=cls._to_verdict_model(revision),
            reason=revision.reason,
            created_at=revision.created_at,
        )

    @classmethod
    def _to_entry_model(
        cls,
        entry: LedgerEntrySchema,
        history: list[LedgerRevisionModel] | None = None,
    ) -> LedgerEntryModel:
        return LedgerEntryModel(
            debate_id=entry.debate_id,
            claim_id=entry.claim_id,
            turn_id=entry.turn_id,
            speaker=DebateSide(entry.speaker),
            claim_text=entry.claim_text,
            status=LedgerStatus(entry.status),
            verdict=cls._to_verdict_model(entry),
            revision=entry.revision,
            created_at=entry.created_at,
            updated_at=entry.updated_at,
            history=history,
        )

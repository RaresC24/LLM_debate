from typing import Protocol

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.models.ledger import DebateSide
from arena.models.transcript import DebateTurnModel, TranscriptModel

FAKE_DEBATE_ID = "demo-debate"
FAKE_TRANSCRIPT = TranscriptModel(
    debate_id=FAKE_DEBATE_ID,
    motion="Nuclear energy should replace fossil fuels for electricity generation.",
    turns=[
        DebateTurnModel(
            turn_id="t1",
            round=1,
            speaker=DebateSide.PRO,
            text="France gets 80% of its electricity from nuclear power, and its "
            "grid is among the cleanest in Europe.",
        ),
        DebateTurnModel(
            turn_id="t2",
            round=1,
            speaker=DebateSide.CON,
            text="The PRO side forgets cost: Flamanville 3 took seventeen years to "
            "build. Solar got about 85% cheaper in a decade.",
        ),
    ],
)


class TranscriptReader(Protocol):
    """Reads what was said in a debate, as the orchestrator recorded it (P5)."""

    async def read(self, debate_id: str) -> TranscriptModel:
        """
        :param debate_id: Id of the debate
        :return: The debate's transcript so far
        :raises AppException: DEBATE_NOT_FOUND when there is no such debate
        """
        ...


class FakeTranscriptReader:
    """Serves one fake debate until the orchestrator's transcripts are merged."""

    async def read(self, debate_id: str) -> TranscriptModel:
        """
        Return the fake debate's transcript.

        :raises AppException: DEBATE_NOT_FOUND for any other debate
        """
        if debate_id != FAKE_DEBATE_ID:
            raise AppException(
                AppErrorCode.DEBATE_NOT_FOUND, details=[{"debate_id": debate_id}]
            )
        return FAKE_TRANSCRIPT

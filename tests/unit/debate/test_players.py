from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from arena.debate.memory import SummaryMemory, TrimmingMemory, build_context
from arena.debate.models import (
    AnswerReplyModel,
    CheckedClaimModel,
    ClaimStatus,
    NotesReplyModel,
    Side,
    SpeechReplyModel,
    TurnModel,
    VerdictLabel,
)
from arena.debate.players import Player

MODEL_NAME = "debater-model"


def build_claim(label: VerdictLabel, status: ClaimStatus) -> CheckedClaimModel:
    return CheckedClaimModel(
        id="c1",
        turn=0,
        side="PRO",
        text=f"{label} fact",
        label=label,
        reason="Because.",
        status=status,
    )


def get_prompt(llm_client_mock: AsyncMock) -> str:
    llm_messages = llm_client_mock.complete_structured.await_args.args[2]
    return "\n".join(message.content for message in llm_messages)


class TestPlayer:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("side", "stance", "goal"),
        [("PRO", "FOR", "is right"), ("CON", "AGAINST", "is wrong")],
    )
    async def test_speak_tells_the_model_its_side(
        self, side: Side, stance: str, goal: str
    ) -> None:
        llm_client_mock = AsyncMock()
        llm_client_mock.complete_structured.return_value = SpeechReplyModel(speech="Hi")

        turn = await Player(side, llm_client_mock, MODEL_NAME).speak(
            "Ban cars.", "opening", "Nobody has spoken yet."
        )

        assert turn == TurnModel(side=side, kind="opening", text="Hi")
        prompt = get_prompt(llm_client_mock)
        assert f'You argue {stance} this motion: "Ban cars."' in prompt
        assert f"the motion {goal}" in prompt
        assert "Nobody has spoken yet." in prompt

    @pytest.mark.asyncio
    async def test_answer_shows_the_model_the_claim_and_the_reason(self) -> None:
        answer_reply_model = AnswerReplyModel(thinking="", action="retract", defence="")
        llm_client_mock = AsyncMock()
        llm_client_mock.complete_structured.return_value = answer_reply_model

        answer = await Player("PRO", llm_client_mock, MODEL_NAME).answer(
            "Ban cars.", build_claim("Refuted-major", "open")
        )

        assert answer == answer_reply_model
        prompt = get_prompt(llm_client_mock)
        assert "Refuted-major fact" in prompt
        assert "Because." in prompt

    @pytest.mark.parametrize("speech", ["", "word " * 251])
    def test_empty_and_too_long_speeches_are_refused(self, speech: str) -> None:
        with pytest.raises(ValidationError):
            SpeechReplyModel(speech=speech)

    def test_a_defence_without_a_text_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            AnswerReplyModel(thinking="", action="defend", defence=" ")


class TestMemory:
    @pytest.mark.asyncio
    async def test_update_summary_adds_the_newest_speech(self) -> None:
        llm_client_mock = AsyncMock()
        llm_client_mock.complete_structured.return_value = NotesReplyModel(notes="New")

        summary = await SummaryMemory(llm_client_mock, MODEL_NAME).update_summary(
            "Ban cars.", "Old", TurnModel(side="PRO", kind="opening", text="Hello")
        )

        assert summary == "New"
        assert "Notes so far:\nOld" in get_prompt(llm_client_mock)
        assert "New speech by PRO:\nHello" in get_prompt(llm_client_mock)

    def test_both_players_see_refuted_claims_but_not_the_others(self) -> None:
        turns = [TurnModel(side="PRO", kind="opening", text="hello")]
        claims = [
            build_claim("Refuted-major", "retracted"),
            build_claim("Supported", "final"),
        ]

        pro_context = build_context(TrimmingMemory(), "PRO", "", turns, claims)
        con_context = build_context(TrimmingMemory(), "CON", "", turns, claims)

        assert 'YOU said: "Refuted-major fact"' in pro_context
        assert 'YOUR OPPONENT said: "Refuted-major fact"' in con_context
        assert "Supported fact" not in con_context

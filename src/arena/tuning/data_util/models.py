"""Validated JSONL shapes for the verifier dataset."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator

from .responses import Verdict, VerifierResponse

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class DatasetRecord(BaseModel):
    """Base validation rules shared by every prepared dataset record."""

    model_config = ConfigDict(extra="forbid", strict=True)


class Evidence(DatasetRecord):
    """One evidence passage together with its question and source metadata."""

    question: str
    answer: NonEmptyText
    source_url: str | None
    boolean_explanation: str | None = None


class VerifierInput(DatasetRecord):
    """The claim and evidence presented to the verifier as its input."""

    claim: NonEmptyText
    evidence: list[Evidence]


class EvaluationExample(DatasetRecord):
    """A held-out claim whose expected verdict is used to score predictions."""

    id: NonEmptyText
    claim: NonEmptyText
    evidence: list[Evidence]
    expected_verdict: Verdict


class ChatMessage(DatasetRecord):
    """One role-labelled message in a training conversation."""

    role: Literal["system", "user", "assistant"]
    content: str


class TrainingExample(DatasetRecord):
    """One supervised example: system prompt, verifier input, target answer."""

    id: NonEmptyText
    messages: list[ChatMessage]

    @model_validator(mode="after")
    def validate_verifier_conversation(self) -> Self:
        """Reject conversations with wrong roles or malformed input/output JSON.

        This runs after Pydantic has checked the individual message fields.
        It also calls the parsing helpers so a row is fully validated on load.
        """
        if [message.role for message in self.messages] != [
            "system",
            "user",
            "assistant",
        ]:
            raise ValueError(
                "Expected system, user, and assistant messages in that order"
            )
        self.parse_input()
        self.parse_response()
        return self

    def parse_input(self) -> VerifierInput:
        """Parse the user message content into a validated verifier input."""
        return VerifierInput.model_validate_json(self.messages[1].content)

    def parse_response(self) -> VerifierResponse:
        """Parse the assistant target content into a validated verdict answer."""
        return VerifierResponse.model_validate_json(self.messages[2].content)

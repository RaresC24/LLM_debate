"""Validated JSONL shapes for the verifier dataset."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator

from .responses import Verdict, VerifierResponse

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class DatasetRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Evidence(DatasetRecord):
    question: str
    answer: NonEmptyText
    source_url: str | None
    boolean_explanation: str | None = None


class VerifierInput(DatasetRecord):
    claim: NonEmptyText
    evidence: list[Evidence]


class EvaluationExample(DatasetRecord):
    id: NonEmptyText
    claim: NonEmptyText
    evidence: list[Evidence]
    expected_verdict: Verdict


class ChatMessage(DatasetRecord):
    role: Literal["system", "user", "assistant"]
    content: str


class TrainingExample(DatasetRecord):
    id: NonEmptyText
    messages: list[ChatMessage]

    @model_validator(mode="after")
    def validate_verifier_conversation(self) -> Self:
        if [message.role for message in self.messages] != ["system", "user", "assistant"]:
            raise ValueError("Expected system, user, and assistant messages in that order")
        self.parse_input()
        self.parse_response()
        return self

    def parse_input(self) -> VerifierInput:
        return VerifierInput.model_validate_json(self.messages[1].content)

    def parse_response(self) -> VerifierResponse:
        return VerifierResponse.model_validate_json(self.messages[2].content)

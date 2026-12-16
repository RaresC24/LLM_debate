from enum import StrEnum
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field


class LlmMessageRole(StrEnum):
    """Who wrote a message of a chat with a model."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class LlmMessageModel(BaseModel):
    """One message of a chat sent to a model."""

    model_config = ConfigDict(frozen=True)

    role: LlmMessageRole = Field(description="Who wrote the message")
    content: str = Field(description="Text of the message")


class LlmJsonSchemaModel(BaseModel):
    """The JSON schema a structured answer must match, named for the model server."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(description="Name of the expected shape")
    json_schema: dict[str, Any] = Field(
        validation_alias=AliasChoices("json_schema", "schema"),
        serialization_alias="schema",
        description="JSON schema the answer must match",
    )
    strict: bool | None = Field(default=None, description="Enforce the schema")


class LlmResponseFormatModel(BaseModel):
    """Asks the model server for an answer that matches a JSON schema."""

    model_config = ConfigDict(frozen=True)

    type: Literal["json_schema"] = Field(
        default="json_schema", description="Kind of constrained answer"
    )
    json_schema: LlmJsonSchemaModel = Field(description="Schema of the answer")


class ChatCompletionRequestModel(BaseModel):
    """Body of a chat completion request to the OpenAI-compatible API."""

    model_config = ConfigDict(frozen=True)

    model: str = Field(description="Name of the model, as the model server knows it")
    messages: list[LlmMessageModel] = Field(min_length=1, description="The chat")
    temperature: float | None = Field(
        default=None, ge=0, description="Sampling temperature; unset uses the default"
    )
    seed: int | None = Field(
        default=None, description="Sampling seed, for an answer that can be repeated"
    )
    max_tokens: int | None = Field(default=None, gt=0, description="Generation limit")
    reasoning_effort: str | None = Field(
        default=None, description='How much to think first; "none" turns it off'
    )
    response_format: LlmResponseFormatModel | None = Field(
        default=None, description="Shape the answer must have; unset for free text"
    )


class ChatCompletionMessageModel(BaseModel):
    """The message a model answered with."""

    content: str | None = Field(
        default=None, description="Text of the answer; None when the model gave none"
    )


class ChatCompletionChoiceModel(BaseModel):
    """One answer of a chat completion."""

    message: ChatCompletionMessageModel = Field(description="The answer")


class ChatCompletionUsageModel(BaseModel):
    """Tokens a chat completion used, as the model server counts them."""

    prompt_tokens: int = Field(default=0, ge=0, description="Tokens sent")
    completion_tokens: int = Field(default=0, ge=0, description="Tokens answered")


class ChatCompletionResponseModel(BaseModel):
    """Body of a chat completion answer; fields the app doesn't read are ignored."""

    choices: list[ChatCompletionChoiceModel] = Field(
        min_length=1, description="The answers; the app asks for one"
    )
    usage: ChatCompletionUsageModel | None = Field(
        default=None, description="Tokens used; None when the server doesn't say"
    )


class ModelEntryModel(BaseModel):
    """One model the model server offers."""

    id: str = Field(description="Name of the model, as requests name it")


class ModelListResponseModel(BaseModel):
    """Body of the model list answer; fields the app doesn't read are ignored."""

    data: list[ModelEntryModel] = Field(description="The models the server offers")

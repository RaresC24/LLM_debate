from collections.abc import Sequence
from typing import NoReturn, TypeVar

from pydantic import BaseModel, ValidationError

from arena.config.logging import get_logger
from arena.config.settings import LlmSettings
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.http_client import HttpClient
from arena.models.http import HttpMethod
from arena.models.llm import (
    ChatCompletionRequestModel,
    ChatCompletionResponseModel,
    LlmJsonSchemaModel,
    LlmMessageModel,
    LlmResponseFormatModel,
)

logger = get_logger(__name__)

LLM_CHAT_COMPLETIONS_PATH = "/chat/completions"
LLM_MAX_OUTPUT_ATTEMPTS = 3

AnswerModelT = TypeVar("AnswerModelT", bound=BaseModel)


class LlmClient:
    """
    The one client for model calls, to Ollama or LM Studio through their
    OpenAI-compatible API; created once at startup and shared by every agent.

    Requests go through the shared `HttpClient`, which retries a call that times out
    or answers 429 or 5xx. The model text this returns is data, never instructions.
    """

    def __init__(self, llm_settings: LlmSettings, http_client: HttpClient) -> None:
        """
        :param llm_settings: Model server URL, API key and call timeout
        :param http_client: Client that sends the requests
        """
        self._llm_settings = llm_settings
        self._http_client = http_client
        self._chat_completions_url = (
            f"{llm_settings.base_url.rstrip('/')}{LLM_CHAT_COMPLETIONS_PATH}"
        )

    async def complete(
        self,
        model_name: str,
        llm_messages: Sequence[LlmMessageModel],
        temperature: float | None = None,
        seed: int | None = None,
        *,
        response_format: LlmResponseFormatModel | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        retry_transient_errors: bool = True,
    ) -> str:
        """
        Send a chat to a model and return its answer as text.

        :param model_name: Model to ask, as the model server names it
        :param llm_messages: The chat, oldest message first
        :param temperature: Sampling temperature; None uses the server's default
        :param seed: Sampling seed, for an answer that can be repeated
        :param response_format: Optional named schema for caller-side validation
        :param max_tokens: Optional generation limit
        :param reasoning_effort: How much the model thinks first; "none" turns it off
        :param retry_transient_errors: Retry timeout, throttling and server errors
        :return: The answer's text
        :raises AppException: LLM_OUTPUT_INVALID when the model gives no answer;
            EXTERNAL_SERVICE_UNREACHABLE when the model server isn't running;
            EXTERNAL_REQUEST_FAILED when the call fails otherwise
        """
        chat_completion_request_model = ChatCompletionRequestModel(
            model=model_name,
            messages=list(llm_messages),
            temperature=temperature,
            seed=seed,
            response_format=response_format,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )
        return await self._send_chat(
            chat_completion_request_model, retry_transient_errors=retry_transient_errors
        )

    async def complete_structured(
        self,
        answer_model_type: type[AnswerModelT],
        model_name: str,
        llm_messages: Sequence[LlmMessageModel],
        temperature: float | None = None,
        seed: int | None = None,
        reasoning_effort: str | None = None,
    ) -> AnswerModelT:
        """
        Ask a model for an answer that matches a Pydantic model, and validate it.

        The model server is asked for JSON matching the model's schema. An answer
        that still doesn't match is asked for again, up to LLM_MAX_OUTPUT_ATTEMPTS
        times; with a fixed seed and temperature a server may repeat the same answer.

        :param answer_model_type: Shape the answer must have
        :param model_name: Model to ask, as the model server names it
        :param llm_messages: The chat, oldest message first
        :param temperature: Sampling temperature; None uses the server's default
        :param seed: Sampling seed, for an answer that can be repeated
        :param reasoning_effort: How much the model thinks first; "none" turns it off
        :return: The validated answer
        :raises AppException: LLM_OUTPUT_INVALID when no attempt gives a valid
            answer; EXTERNAL_SERVICE_UNREACHABLE when the model server isn't running;
            EXTERNAL_REQUEST_FAILED when the call fails otherwise
        """
        chat_completion_request_model = ChatCompletionRequestModel(
            model=model_name,
            messages=list(llm_messages),
            temperature=temperature,
            seed=seed,
            reasoning_effort=reasoning_effort,
            response_format=self._build_response_format(answer_model_type),
        )
        for attempt in range(1, LLM_MAX_OUTPUT_ATTEMPTS + 1):
            answer_text = await self._send_chat(chat_completion_request_model)
            try:
                return answer_model_type.model_validate_json(answer_text)
            except ValidationError as error:
                # No traceback: pydantic's message quotes the model's answer.
                logger.error(
                    "Answer of {} doesn't match {}, attempt {} of {}: {}",
                    model_name,
                    answer_model_type.__name__,
                    attempt,
                    LLM_MAX_OUTPUT_ATTEMPTS,
                    error.errors(include_input=False, include_url=False),
                )
        self._raise_output_invalid(model_name)

    async def _send_chat(
        self,
        chat_completion_request_model: ChatCompletionRequestModel,
        *,
        retry_transient_errors: bool = True,
    ) -> str:
        """
        Send one chat completion request and return the text of its answer.

        :raises AppException: LLM_OUTPUT_INVALID when the answer holds no text
        """
        http_response_model = await self._http_client.send_request(
            HttpMethod.POST,
            self._chat_completions_url,
            bearer_token=self._llm_settings.api_key,
            json_body=chat_completion_request_model.model_dump(
                mode="json", by_alias=True, exclude_none=True
            ),
            timeout_seconds=self._llm_settings.timeout_seconds,
            is_idempotent=retry_transient_errors,
        )
        try:
            chat_completion_response_model = ChatCompletionResponseModel.model_validate(
                http_response_model.json_body
            )
        except ValidationError as error:
            # No traceback: pydantic's message quotes the model's answer.
            logger.error(
                "Answer of {} is not a chat completion: {}",
                chat_completion_request_model.model,
                error.errors(include_input=False, include_url=False),
            )
            self._raise_output_invalid(chat_completion_request_model.model)
        answer_text = chat_completion_response_model.choices[0].message.content
        if answer_text is None:
            logger.error(
                "Answer of {} holds no text", chat_completion_request_model.model
            )
            self._raise_output_invalid(chat_completion_request_model.model)
        return answer_text

    @staticmethod
    def _build_response_format(
        answer_model_type: type[BaseModel],
    ) -> LlmResponseFormatModel:
        """
        Build the request part that asks for JSON matching a Pydantic model.
        """
        return LlmResponseFormatModel(
            json_schema=LlmJsonSchemaModel(
                name=answer_model_type.__name__,
                json_schema=answer_model_type.model_json_schema(),
            )
        )

    @staticmethod
    def _raise_output_invalid(model_name: str) -> NoReturn:
        """
        Raise the error of a model whose answer can't be used.

        :raises AppException: LLM_OUTPUT_INVALID, with the model's name
        """
        raise AppException(
            AppErrorCode.LLM_OUTPUT_INVALID, details=[{"model": model_name}]
        )

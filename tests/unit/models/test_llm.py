from arena.models.llm import (
    ChatCompletionRequestModel,
    LlmJsonSchemaModel,
    LlmMessageModel,
    LlmMessageRole,
    LlmResponseFormatModel,
)


class TestChatCompletionRequestModel:
    def test_serializes_the_schema_under_the_name_the_api_expects(self) -> None:
        chat_completion_request_model = ChatCompletionRequestModel(
            model="debater-model",
            messages=[LlmMessageModel(role=LlmMessageRole.USER, content="Hi")],
            response_format=LlmResponseFormatModel(
                json_schema=LlmJsonSchemaModel(
                    name="Verdict", json_schema={"type": "object"}
                )
            ),
        )

        request_body = chat_completion_request_model.model_dump(
            mode="json", by_alias=True, exclude_none=True
        )

        assert request_body == {
            "model": "debater-model",
            "messages": [{"role": "user", "content": "Hi"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "Verdict", "schema": {"type": "object"}},
            },
        }

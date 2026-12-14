from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class HttpMethod(StrEnum):
    """HTTP methods the shared client sends."""

    GET = "GET"
    POST = "POST"
    PUT = "PUT"
    PATCH = "PATCH"
    DELETE = "DELETE"


class HttpResponseModel(BaseModel):
    """An answer the shared HTTP client received."""

    model_config = ConfigDict(frozen=True)

    status_code: int = Field(description="HTTP status of the answer")
    headers: dict[str, str] = Field(description="Response headers")
    content: bytes = Field(description="Body as received, e.g. a downloaded file")
    text: str = Field(description="Body as text")
    json_body: Any = Field(description="Body parsed as JSON; None when it isn't JSON")

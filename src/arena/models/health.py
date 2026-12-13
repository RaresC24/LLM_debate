from pydantic import BaseModel, ConfigDict, Field


class HealthResponseModel(BaseModel):
    """Answer of the health check: the app is up and reaches its stores."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(description="App name")
    version: str = Field(description="App version")

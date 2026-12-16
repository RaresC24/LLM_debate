from pydantic import BaseModel, ConfigDict, Field


class HealthResponseModel(BaseModel):
    """Answer of the health check: the app is up and reaches its stores."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(description="App name")
    version: str = Field(description="App version")


class ModelServerHealthModel(BaseModel):
    """Answer of the model server check: it is up and offers these models."""

    model_config = ConfigDict(frozen=True)

    base_url: str = Field(description="URL of the model server's API")
    models: list[str] = Field(description="Models it offers, by name")

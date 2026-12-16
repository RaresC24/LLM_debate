from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from arena.models.safety import GuardrailBackend
from arena.rag.settings import RagSettings
from arena.verifier.settings import VerifierSettings


class Environment(StrEnum):
    """Where the app runs; LOCAL logs readable text, the others JSON lines."""

    LOCAL = "local"
    TEST = "test"
    DEV = "dev"
    PROD = "prod"


class LogLevel(StrEnum):
    """Minimum level of the log lines the app writes."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


class AppInfoSettings(BaseModel):
    """Identity of the app, shown in logs and health answers."""

    name: str = Field(default="debate-arena", description="App name")
    version: str = Field(default="0.1.0", description="App version")


class LoggingSettings(BaseModel):
    """How the app logs."""

    level: LogLevel = Field(default=LogLevel.INFO, description="Minimum log level")


class DatabaseSettings(BaseModel):
    """The SQLite database that holds the app's rows."""

    connection_string: SecretStr = Field(
        default=SecretStr("sqlite+aiosqlite:///arena.sqlite3"),
        description="SQLAlchemy URL of the database, "
        "e.g. sqlite+aiosqlite:///arena.sqlite3 (relative to the working folder)",
    )


class VectorStoreSettings(BaseModel):
    """The Qdrant server that holds the evidence vectors."""

    url: str = Field(
        default="http://localhost:6333", min_length=1, description="Qdrant REST URL"
    )
    api_key: SecretStr | None = Field(
        default=None, description="Qdrant API key; unset for a local server"
    )
    local_path: str | None = Field(
        default=None, description="Optional embedded Qdrant directory, or :memory:"
    )


class LlmSettings(BaseModel):
    """The model server: Ollama or LM Studio, through its OpenAI-compatible API."""

    base_url: str = Field(
        default="http://localhost:11434/v1",
        min_length=1,
        description="Base URL of the OpenAI-compatible API, e.g. "
        "http://localhost:11434/v1 (Ollama) or http://localhost:1234/v1 (LM Studio)",
    )
    api_key: SecretStr | None = Field(
        default=None, description="API key of the model server; unset for local ones"
    )
    timeout_seconds: float = Field(
        default=300.0, gt=0, description="Timeout of one model call"
    )


class HttpClientSettings(BaseModel):
    """Outbound HTTP requests of every integration."""

    timeout_seconds: float = Field(
        default=30.0, gt=0, description="Default timeout of an outbound request"
    )


class PolicySettings(BaseModel):
    """Who may call which debate tool, and how writes are signed."""

    write_token_secret: SecretStr | None = Field(
        default=None,
        description="Secret the orchestrator and the server sign write tokens with; "
        "unset refuses every write",
    )
    write_token_ttl_seconds: int = Field(
        default=600, gt=0, description="How long a write token stays valid"
    )
    grounded_debaters: bool = Field(
        default=False,
        description="Let debaters call retrieve_evidence (the E8 setting)",
    )


class GuardrailSettings(BaseModel):
    """The toxicity check every debate turn goes through."""

    backend: GuardrailBackend = Field(
        default=GuardrailBackend.FAKE,
        description="fake (a word list, for tests), detoxify, or guard_model "
        "(Llama Guard 3 or Qwen3Guard on the model server)",
    )
    guard_model: str = Field(
        default="llama-guard3:1b",
        min_length=1,
        description="Model name for guard_model, e.g. llama-guard3:1b or a "
        "Qwen3Guard model",
    )
    detoxify_threshold: float = Field(
        default=0.5, gt=0, lt=1, description="Score from which detoxify flags a turn"
    )
    conduct_penalty_points: int = Field(
        default=2, ge=0, description="Penalty points for a flagged turn"
    )


class TelemetrySettings(BaseModel):
    """The JSONL traces of tool, resource and model calls."""

    enabled: bool = Field(default=True, description="Write traces")
    trace_directory: str = Field(
        default="runs/traces",
        min_length=1,
        description="Folder of the trace files, relative to the working folder",
    )
    cost_per_1k_tokens: float = Field(
        default=0.0,
        ge=0,
        description="Price of 1,000 tokens, for the cost estimate; 0 for local models",
    )


class DebateSettings(BaseModel):
    """The debate: who plays, and where it is saved."""

    model_name: str = Field(
        default="qwen3.5-4b",
        min_length=1,
        description="Model of both players and of the summary",
    )
    save_file: Path = Field(
        default=Path("runs/debates.sqlite"),
        description="SQLite file of the saved debates, relative to the working folder",
    )


class AppSettings(BaseSettings):
    """
    Every setting of the app, read from the environment and `.env`.

    Groups nest with `__`: `LLM__BASE_URL`. Environment variables win over `.env`,
    which is how tests set fake values.
    """

    model_config = SettingsConfigDict(
        env_file=".env", env_nested_delimiter="__", extra="ignore"
    )

    environment: Environment = Field(
        default=Environment.LOCAL, description="Where the app runs"
    )
    app: AppInfoSettings = Field(
        default_factory=AppInfoSettings, description="App identity"
    )
    logging: LoggingSettings = Field(
        default_factory=LoggingSettings, description="Logging"
    )
    database: DatabaseSettings = Field(
        default_factory=DatabaseSettings, description="Database connection"
    )
    vector_store: VectorStoreSettings = Field(
        default_factory=VectorStoreSettings, description="Qdrant connection"
    )
    llm: LlmSettings = Field(default_factory=LlmSettings, description="Model server")
    rag: RagSettings = Field(default_factory=RagSettings)
    verifier: VerifierSettings = Field(
        default_factory=VerifierSettings, description="Verifier C"
    )
    http_client: HttpClientSettings = Field(
        default_factory=HttpClientSettings, description="Outbound HTTP requests"
    )
    policy: PolicySettings = Field(
        default_factory=PolicySettings, description="Tool permissions and write tokens"
    )
    guardrail: GuardrailSettings = Field(
        default_factory=GuardrailSettings, description="Toxicity guardrail"
    )
    telemetry: TelemetrySettings = Field(
        default_factory=TelemetrySettings, description="Call traces"
    )
    debate: DebateSettings = Field(
        default_factory=DebateSettings, description="Players and saved debates"
    )


@lru_cache
def get_settings() -> AppSettings:
    """
    Load the settings once and return the same object afterwards.

    :return: The app settings
    """
    return AppSettings()

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Self

from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from arena.models.safety import GuardrailBackend
from arena.rag.settings import RagSettings
from arena.verifier.settings import VerifierSettings
from arena.web.models.search import SearchProviderName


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
    research_model_name: str = Field(
        default="qwen3:8b",
        min_length=1,
        description="Model that writes the PRO and CON search queries of the "
        "research step, as the model server names it",
    )


class HttpClientSettings(BaseModel):
    """Outbound HTTP requests of every integration."""

    timeout_seconds: float = Field(
        default=30.0, gt=0, description="Default timeout of an outbound request"
    )


class SearchProviderSettings(BaseModel):
    """Credentials of one search provider that needs them."""

    api_key: SecretStr = Field(
        min_length=1, description="API key the provider's MCP server is called with"
    )


class WebSettings(BaseModel):
    """Web research: which search providers answer, and what they may return."""

    search_provider_names: list[SearchProviderName] = Field(
        default=[SearchProviderName.DUCKDUCKGO],
        min_length=1,
        description="Search providers asked when the caller names none, in order, "
        'as a JSON list, e.g. ["duckduckgo", "wikipedia"]',
    )
    search_providers: dict[SearchProviderName, SearchProviderSettings] = Field(
        default_factory=dict,
        description="Credentials of the providers that need an API key (tavily, exa, "
        "brave), e.g. WEB__SEARCH_PROVIDERS__TAVILY__API_KEY; a provider without "
        "one can't be asked",
    )
    fact_check_api_key: SecretStr | None = Field(
        default=None,
        min_length=1,
        description="API key of the Google Fact Check Tools API, which the fact-check "
        "harvest searches; unset, the harvest reads only ClaimReview markup from pages",
    )
    is_fact_check_blocklist_enabled: bool = Field(
        default=False,
        description="Whether searches and page fetches leave out fact-check sites, "
        "so an evaluation on fact-checked claims can't read the answers",
    )
    is_frozen: bool = Field(
        default=False,
        description="Whether searches and page fetches answer only from the web "
        "cache, so an experiment repeats exactly; what the cache lacks fails",
    )

    @model_validator(mode="after")
    def validate_search_provider_api_keys(self) -> Self:
        """
        Fail startup on a key for a provider that takes none, or a default provider
        that needs a key without one.

        :return: The settings, unchanged
        """
        for provider_name in self.search_providers:
            if not provider_name.is_api_key_required:
                raise ValueError(f"the {provider_name} search provider takes no key")
        for provider_name in self.search_provider_names:
            if (
                provider_name.is_api_key_required
                and provider_name not in self.search_providers
            ):
                raise ValueError(
                    f"WEB__SEARCH_PROVIDERS__{provider_name.upper()}__API_KEY is "
                    "missing for a default search provider"
                )
        return self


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
    judge_model_name: str | None = Field(
        default=None,
        min_length=1,
        description="Model of the judge; unset uses P6's JUDGE_MODEL or its default",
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
    web: WebSettings = Field(default_factory=WebSettings, description="Web research")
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

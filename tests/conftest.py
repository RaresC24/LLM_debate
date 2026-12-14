import os

from arena.config.settings import AppSettings

# Tests never read .env: only the fake values below and the defaults.
AppSettings.model_config["env_file"] = None
os.environ.update(
    {
        "ENVIRONMENT": "test",
        "APP__NAME": "arena-test",
        "APP__VERSION": "0.0.0",
        "DATABASE__CONNECTION_STRING": "sqlite+aiosqlite:///:memory:",
        "VECTOR_STORE__URL": "http://qdrant.test:6333",
        "LLM__BASE_URL": "http://models.test/v1",
        "TELEMETRY__ENABLED": "false",
    }
)

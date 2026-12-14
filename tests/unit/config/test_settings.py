import pytest
from pydantic import SecretStr, ValidationError

from arena.config.settings import AppSettings, Environment, LogLevel


class TestAppSettings:
    def test_reads_nested_groups_from_the_environment(self) -> None:
        app_settings = AppSettings()

        assert app_settings.environment is Environment.TEST
        assert app_settings.app.name == "arena-test"
        assert app_settings.llm.base_url == "http://models.test/v1"
        assert app_settings.vector_store.url == "http://qdrant.test:6333"

    def test_reads_secrets_as_secret_strings(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LLM__API_KEY", "fake-key")

        app_settings = AppSettings()

        assert app_settings.llm.api_key == SecretStr("fake-key")
        assert "fake-key" not in repr(app_settings)

    def test_uses_defaults_for_unset_values(self) -> None:
        app_settings = AppSettings()

        assert app_settings.logging.level is LogLevel.INFO
        assert app_settings.vector_store.api_key is None
        assert app_settings.llm.timeout_seconds == 300.0

    def test_fails_when_a_value_is_invalid(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LOGGING__LEVEL", "VERBOSE")

        with pytest.raises(ValidationError):
            AppSettings()

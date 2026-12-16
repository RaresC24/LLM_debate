import pytest
from pydantic import SecretStr, ValidationError

from arena.config.settings import AppSettings, Environment, LogLevel
from arena.web.models.search import SearchProviderName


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
        assert app_settings.llm.research_model_name == "qwen3:8b"

    def test_fails_when_a_value_is_invalid(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LOGGING__LEVEL", "VERBOSE")

        with pytest.raises(ValidationError):
            AppSettings()

    def test_asks_duckduckgo_shows_fact_check_sites_and_goes_online_by_default(
        self,
    ) -> None:
        app_settings = AppSettings()

        assert app_settings.web.search_provider_names == [SearchProviderName.DUCKDUCKGO]
        assert app_settings.web.is_fact_check_blocklist_enabled is False
        assert app_settings.web.is_frozen is False

    def test_reads_the_search_providers_as_a_json_list(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("WEB__SEARCH_PROVIDER_NAMES", '["wikipedia", "duckduckgo"]')

        app_settings = AppSettings()

        assert app_settings.web.search_provider_names == [
            SearchProviderName.WIKIPEDIA,
            SearchProviderName.DUCKDUCKGO,
        ]

    @pytest.mark.parametrize("search_provider_names", ['["altavista"]', "[]"])
    def test_fails_when_the_search_providers_are_unknown_or_none(
        self, monkeypatch: pytest.MonkeyPatch, search_provider_names: str
    ) -> None:
        monkeypatch.setenv("WEB__SEARCH_PROVIDER_NAMES", search_provider_names)

        with pytest.raises(ValidationError):
            AppSettings()

    def test_reads_the_search_provider_keys_by_provider_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("WEB__SEARCH_PROVIDERS__TAVILY__API_KEY", "fake-tavily-key")
        monkeypatch.setenv("WEB__SEARCH_PROVIDER_NAMES", '["tavily", "duckduckgo"]')

        app_settings = AppSettings()

        search_providers = app_settings.web.search_providers
        assert list(search_providers) == [SearchProviderName.TAVILY]
        assert (
            search_providers[SearchProviderName.TAVILY].api_key.get_secret_value()
            == "fake-tavily-key"
        )

    @pytest.mark.parametrize(
        ("variable_name", "value"),
        [
            ("WEB__SEARCH_PROVIDERS__DUCKDUCKGO__API_KEY", "fake-key"),
            ("WEB__SEARCH_PROVIDERS__BRAVE__API_KEY", ""),
            ("WEB__SEARCH_PROVIDER_NAMES", '["exa"]'),
        ],
    )
    def test_fails_on_a_key_for_a_free_provider_or_a_default_provider_without_one(
        self, monkeypatch: pytest.MonkeyPatch, variable_name: str, value: str
    ) -> None:
        monkeypatch.setenv(variable_name, value)

        with pytest.raises(ValidationError):
            AppSettings()

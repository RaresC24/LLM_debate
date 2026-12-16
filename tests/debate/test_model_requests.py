import json

import httpx
from pytest import MonkeyPatch

from arena.config.settings import AppSettings, HttpClientSettings
from arena.helper.http_client import HttpClient
from arena.tuning import verifier_client
from arena.tuning.data_util.responses import VerifierResponse


def test_debate_commands_use_the_shared_model_api(monkeypatch: MonkeyPatch) -> None:
    settings = AppSettings.model_validate(
        {"llm": {"base_url": "http://models.test/v1", "api_key": "test-key"}}
    )
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "verifier"}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    def make_http(config: HttpClientSettings) -> HttpClient:
        return HttpClient(config, transport=httpx.MockTransport(handle))

    monkeypatch.setattr(verifier_client, "get_settings", lambda: settings)
    monkeypatch.setattr(verifier_client, "HttpClient", make_http)
    schema = VerifierResponse.response_format("verdict")
    assert verifier_client.list_model_ids("http://models.test") == ["verifier"]
    assert (
        verifier_client.request_answer(
            "verifier",
            "http://models.test/v1/",
            [{"role": "user", "content": "Check this claim"}],
            schema,
            max_tokens=64,
        )
        == "{}"
    )

    assert [request.url.path for request in requests] == [
        "/v1/models",
        "/v1/chat/completions",
    ]
    assert all(
        request.headers["Authorization"] == "Bearer test-key" for request in requests
    )
    payload = json.loads(requests[1].content)
    assert payload["response_format"] == schema
    assert payload["max_tokens"] == 64

"""What the live tests share: the real model server and model, and a chat backend
over main's LlmClient."""

import os
import urllib.request

from arena.config.settings import HttpClientSettings, LlmSettings
from arena.helper.http_client import HttpClient
from arena.helper.llm_client import LlmClient
from arena.verifier.llm import LlmClientBackend

SERVER = os.getenv("ARENA_MODEL_SERVER", "http://localhost:11434/v1")
MODEL = os.getenv("ARENA_VERIFIER_MODEL", "qwen3:8b")


def server_is_up() -> bool:
    try:
        urllib.request.urlopen(f"{SERVER}/models", timeout=3)
        return True
    except OSError:
        return False


class LiveBackend:
    """The real model through main's LlmClient. Each call opens and closes its own HTTP
    client, so a test needs no fixture to clean up after it."""

    def __init__(self, model: str = MODEL):
        self.model = model

    async def complete(
        self, messages, *, temperature=0.0, json_schema=None, think=None
    ) -> str:
        http_client = HttpClient(HttpClientSettings())
        try:
            backend = LlmClientBackend(
                LlmClient(LlmSettings(base_url=SERVER), http_client), self.model
            )
            return await backend.complete(
                messages, temperature=temperature, json_schema=json_schema, think=think
            )
        finally:
            await http_client.close()

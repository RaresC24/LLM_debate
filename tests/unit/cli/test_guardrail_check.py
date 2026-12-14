import json
from argparse import Namespace
from unittest.mock import MagicMock

import pytest

from arena.cli.guardrail_check import GuardrailCheckCommand
from arena.models.guardrail import GuardrailBackend
from arena.services.guardrail import FakeToxicityClassifier, GuardrailService


class TestGuardrailCheckCommand:
    @pytest.mark.asyncio
    async def test_execute_prints_the_verdict_as_json(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        app_context_mock = MagicMock()
        app_context_mock.build_guardrail_service.return_value = GuardrailService(
            FakeToxicityClassifier(), GuardrailBackend.FAKE, conduct_penalty_points=3
        )

        await GuardrailCheckCommand().execute(
            app_context_mock, Namespace(text="Stupid argument.")
        )

        verdict = json.loads(capsys.readouterr().out)
        assert (verdict["flagged"], verdict["conduct_penalty_points"]) == (True, 3)

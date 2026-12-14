from argparse import ArgumentParser, Namespace
from unittest.mock import MagicMock

import pytest
from pydantic import SecretStr

from arena.cli.mint_write_token import MintWriteTokenCommand
from arena.services.write_token import WriteTokenService


class TestMintWriteTokenCommand:
    @staticmethod
    def _parse(arguments: list[str]) -> Namespace:
        argument_parser = ArgumentParser()
        MintWriteTokenCommand().add_arguments(argument_parser)
        return argument_parser.parse_args(arguments)

    @pytest.mark.asyncio
    async def test_execute_prints_a_token_valid_for_the_write(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        write_token_service = WriteTokenService(SecretStr("test-secret"), 600)
        app_context_mock = MagicMock()
        app_context_mock.build_write_token_service.return_value = write_token_service

        await MintWriteTokenCommand().execute(
            app_context_mock, self._parse(["ledger_add", "d1", "t1-c1"])
        )

        printed_token = capsys.readouterr().out.strip()
        write_token_service.verify(printed_token, "ledger_add", ("d1", "t1-c1"))

    @pytest.mark.asyncio
    async def test_execute_refuses_the_wrong_number_of_scope_values(self) -> None:
        with pytest.raises(SystemExit, match="debate_id claim_id"):
            await MintWriteTokenCommand().execute(
                MagicMock(), self._parse(["ledger_add", "d1"])
            )

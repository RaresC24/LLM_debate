from argparse import ArgumentParser, Namespace

from arena.app_context import AppContext
from arena.cli.command import Command
from arena.services.access_policy import WRITE_TOOL_SCOPE_ARGUMENTS


class MintWriteTokenCommand(Command):
    """`mint-write-token`: sign a token for one write, as the orchestrator does."""

    @property
    def name(self) -> str:
        """Name typed on the command line."""
        return "mint-write-token"

    @property
    def help_text(self) -> str:
        """One line telling the user what the command does."""
        return "Sign a write token for one ledger write or ingest, and print it"

    def add_arguments(self, argument_parser: ArgumentParser) -> None:
        """
        Take the write tool and the values the write targets.

        :param argument_parser: The command's parser
        """
        argument_parser.add_argument(
            "tool", choices=sorted(WRITE_TOOL_SCOPE_ARGUMENTS), help="the write tool"
        )
        argument_parser.add_argument(
            "scope",
            nargs="+",
            help="the values the write targets, in order: debate_id claim_id for "
            "the ledger tools, motion_id url for ingest",
        )

    async def execute(self, app_context: AppContext, arguments: Namespace) -> None:
        """
        Print the token to stdout, alone, so a script can capture it.

        :param app_context: Open context whose write-token service signs
        :param arguments: The parsed arguments: tool and scope
        :raises AppException: WRITE_TOKEN_INVALID when no secret is set
        """
        expected_count = len(WRITE_TOOL_SCOPE_ARGUMENTS[arguments.tool])
        if len(arguments.scope) != expected_count:
            raise SystemExit(
                f"{arguments.tool} needs {expected_count} values: "
                + " ".join(WRITE_TOOL_SCOPE_ARGUMENTS[arguments.tool])
            )
        write_token = app_context.build_write_token_service().mint(
            arguments.tool, arguments.scope
        )
        print(write_token)

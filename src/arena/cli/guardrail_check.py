from argparse import ArgumentParser, Namespace

from arena.app_context import AppContext
from arena.cli.command import Command


class GuardrailCheckCommand(Command):
    """`guardrail-check`: run the toxicity guardrail on one text."""

    @property
    def name(self) -> str:
        """Name typed on the command line."""
        return "guardrail-check"

    @property
    def help_text(self) -> str:
        """One line telling the user what the command does."""
        return "Check one text with the toxicity guardrail and print the verdict"

    def add_arguments(self, argument_parser: ArgumentParser) -> None:
        """
        Take the text to check.

        :param argument_parser: The command's parser
        """
        argument_parser.add_argument("text", help="the text, e.g. a debate turn")

    async def execute(self, app_context: AppContext, arguments: Namespace) -> None:
        """
        Print the verdict as JSON on stdout.

        :param app_context: Open context whose guardrail service is called
        :param arguments: The parsed arguments: the text
        :raises AppException: when the configured classifier can't run
        """
        guardrail_verdict_model = (
            await app_context.build_guardrail_service().check_turn(arguments.text)
        )
        print(guardrail_verdict_model.model_dump_json(indent=2))

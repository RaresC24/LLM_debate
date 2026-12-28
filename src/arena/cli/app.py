import asyncio
from argparse import ArgumentParser, Namespace
from collections.abc import Sequence
from uuid import uuid4

from arena.app_context import AppContext
from arena.cli.command import Command
from arena.cli.compare_memory import CompareMemoryCommand
from arena.cli.debate import DebateCommand
from arena.cli.e7 import E7Command
from arena.cli.health import HealthCommand
from arena.cli.mcp_server import McpServerCommand
from arena.cli.rag import RagCommand
from arena.cli.telemetry_report import TelemetryReportCommand
from arena.cli.verifier import VerifierCommand
from arena.config.logging import get_logger, setup_logging
from arena.config.settings import AppSettings, get_settings
from arena.debate.cli.motion import LoadMotionsCommand
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.request_context import RequestContext
from arena.web.cli.fact_check import HarvestFactChecksCommand
from arena.web.cli.research import ResearchCommand
from arena.web.cli.research_coverage import MeasureResearchCoverageCommand

logger = get_logger(__name__)

CLI_PROGRAM_NAME = "arena"
CLI_SUCCESS_EXIT_CODE = 0
CLI_FAILURE_EXIT_CODE = 1


class CommandLineApp:
    """
    The command line: parses the arguments and runs the one command they name inside
    its own `AppContext` and trace id. Created once by `main.py`.
    """

    def __init__(self) -> None:
        """Build the command list and the parser with one subcommand per command."""
        self._commands_by_name = {
            command.name: command for command in self._list_commands()
        }
        self._argument_parser = self._build_argument_parser(
            list(self._commands_by_name.values())
        )

    def run_command(self, arguments: Sequence[str]) -> int:
        """
        Parse the arguments, set up logging and run the command they name.

        :param arguments: The command-line arguments, without the program name
        :return: The exit code: 0 when the command succeeded, 1 when it failed
        """
        parsed_arguments = self._argument_parser.parse_args(arguments)
        command = self._commands_by_name[parsed_arguments.command_name]
        app_settings = get_settings()
        setup_logging(app_settings.logging.level, app_settings.environment)
        return asyncio.run(
            self._execute_in_context(command, parsed_arguments, app_settings)
        )

    @staticmethod
    async def _execute_in_context(
        command: Command, parsed_arguments: Namespace, app_settings: AppSettings
    ) -> int:
        """
        Run a command in a fresh context under a new trace id; a failure becomes
        one log line and exit code 1.
        """
        trace_id_token = RequestContext.set_trace_id(str(uuid4()))
        try:
            async with AppContext.open(app_settings) as app_context:
                await command.execute(app_context, parsed_arguments)
        except AppException as app_exception:
            # The cause was logged where it was translated to the error code.
            logger.error(
                "Command {} failed with {}: {} {}",
                command.name,
                app_exception.error_code.name,
                app_exception.error_code.message,
                app_exception.details or "",
            )
            return CLI_FAILURE_EXIT_CODE
        except Exception:
            logger.exception(
                "Command {} failed with {}: {}",
                command.name,
                AppErrorCode.INTERNAL_ERROR.name,
                AppErrorCode.INTERNAL_ERROR.message,
            )
            return CLI_FAILURE_EXIT_CODE
        finally:
            RequestContext.reset_trace_id(trace_id_token)
        return CLI_SUCCESS_EXIT_CODE

    @staticmethod
    def _list_commands() -> list[Command]:
        """List every command of the app; a feature adds its commands here."""
        return [
            HealthCommand(),
            McpServerCommand(),
            ResearchCommand(),
            HarvestFactChecksCommand(),
            LoadMotionsCommand(),
            MeasureResearchCoverageCommand(),
            RagCommand(),
            TelemetryReportCommand(),
            VerifierCommand(),
            DebateCommand(),
            CompareMemoryCommand(),
            E7Command(),
        ]

    @staticmethod
    def _build_argument_parser(commands: Sequence[Command]) -> ArgumentParser:
        """Build the parser with one subcommand per command."""
        argument_parser = ArgumentParser(
            prog=CLI_PROGRAM_NAME, description="Real-Time Debate & Fact-Checking Arena"
        )
        subparsers = argument_parser.add_subparsers(
            dest="command_name", required=True, metavar="<command>"
        )
        for command in commands:
            command_parser = subparsers.add_parser(
                command.name, help=command.help_text, description=command.help_text
            )
            command.add_arguments(command_parser)
        return argument_parser

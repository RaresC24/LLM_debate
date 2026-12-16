from argparse import ArgumentParser, Namespace
from pathlib import Path

from arena.app_context import AppContext
from arena.cli.command import Command
from arena.config.settings import get_settings
from arena.services.telemetry_report import (
    build_report,
    list_trace_files,
    read_spans,
    render_markdown,
)


class TelemetryReportCommand(Command):
    """`telemetry-report`: sum the traces into latency, error, token and cost tables."""

    @property
    def name(self) -> str:
        """Name typed on the command line."""
        return "telemetry-report"

    @property
    def help_text(self) -> str:
        """One line telling the user what the command does."""
        return "Print latency, errors, tokens, cost and tool calls per claim"

    def add_arguments(self, argument_parser: ArgumentParser) -> None:
        """
        Take the trace files or folders, and the output format.

        :param argument_parser: The command's parser
        """
        argument_parser.add_argument(
            "paths",
            nargs="*",
            type=Path,
            help="trace files or folders (default: TELEMETRY__TRACE_DIRECTORY)",
        )
        argument_parser.add_argument(
            "--json", action="store_true", help="print JSON instead of markdown"
        )

    async def execute(self, app_context: AppContext, arguments: Namespace) -> None:
        """
        Print the report on stdout.

        :param app_context: Open context (unused: the report reads files only)
        :param arguments: The parsed arguments: paths and format
        """
        telemetry_settings = get_settings().telemetry
        paths = arguments.paths or [Path(telemetry_settings.trace_directory)]
        spans, skipped_lines = read_spans(list_trace_files(paths))
        report = build_report(
            spans, skipped_lines, telemetry_settings.cost_per_1k_tokens
        )
        print(
            report.model_dump_json(indent=2)
            if arguments.json
            else render_markdown(report),
            end="" if not arguments.json else "\n",
        )

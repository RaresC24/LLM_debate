from argparse import ArgumentParser, Namespace
from statistics import mean

from arena.app_context import AppContext
from arena.cli.command import Command
from arena.cli.debate import parse_positive_number
from arena.debate.memory_comparison import measure_memory
from arena.debate.models import MemoryKind

DEFAULT_REPEATS = 3


class CompareMemoryCommand(Command):
    """`compare-memory`: compare the summary with keeping only the last speeches."""

    @property
    def name(self) -> str:
        """Name typed on the command line."""
        return "compare-memory"

    @property
    def help_text(self) -> str:
        """One line telling the user what the command does."""
        return "Compare the two memories of the debaters on a sample debate"

    def add_arguments(self, argument_parser: ArgumentParser) -> None:
        """
        Declare how many times each memory is measured.

        :param argument_parser: The command's parser
        """
        argument_parser.add_argument(
            "--repeats",
            type=parse_positive_number,
            default=DEFAULT_REPEATS,
            help="measure each memory this many times; the table shows the average",
        )

    async def execute(self, app_context: AppContext, arguments: Namespace) -> None:
        """
        Measure both memories on the same speeches and print one table.

        :param app_context: Open context that builds the memories
        :param arguments: The parsed arguments
        :raises AppException: when the model server fails or gives no usable summary
        """
        print(f"Average of {arguments.repeats} runs on the same 8 speeches\n")
        print(
            f"{'memory':<10}{'early points':>14}{'late points':>13}"
            f"{'words read':>12}{'seconds':>9}"
        )
        for memory_kind in MemoryKind:
            memory = app_context.build_debate_memory(memory_kind)
            scores = [await measure_memory(memory) for _ in range(arguments.repeats)]
            early = f"{mean(s.early_kept for s in scores):.1f}/{scores[0].early_total}"
            late = f"{mean(s.late_kept for s in scores):.1f}/{scores[0].late_total}"
            print(
                f"{memory_kind.value:<10}{early:>14}{late:>13}"
                f"{mean(s.words for s in scores):>12.0f}"
                f"{mean(s.seconds for s in scores):>9.1f}",
                flush=True,
            )

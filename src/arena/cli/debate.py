import io
import sys
from argparse import ArgumentParser, ArgumentTypeError, Namespace

from arena.app_context import AppContext
from arena.cli.command import Command
from arena.config.logging import get_logger
from arena.debate.host import DebateState
from arena.debate.models import MemoryKind

logger = get_logger(__name__)

DEFAULT_MOTION = (
    "Nuclear energy should replace fossil fuels for electricity generation."
)
DEFAULT_ROUNDS = 3


def parse_positive_number(text: str) -> int:
    """
    Read a number, such as how many rounds.

    :param text: What was typed
    :return: The number
    :raises ArgumentTypeError: when it isn't a whole number from 1 up
    """
    if not text.isdecimal() or int(text) < 1:
        raise ArgumentTypeError("must be a whole number, 1 or more")
    return int(text)


class DebateCommand(Command):
    """`debate`: run one debate and print it while it happens."""

    @property
    def name(self) -> str:
        """Name typed on the command line."""
        return "debate"

    @property
    def help_text(self) -> str:
        """One line telling the user what the command does."""
        return "Run one debate; an unfinished one continues where it stopped"

    def add_arguments(self, argument_parser: ArgumentParser) -> None:
        """
        Declare the motion, the rounds, the memory and the two switches.

        :param argument_parser: The command's parser
        """
        argument_parser.add_argument("motion", nargs="?", default=DEFAULT_MOTION)
        argument_parser.add_argument(
            "--rounds", type=parse_positive_number, default=DEFAULT_ROUNDS
        )
        argument_parser.add_argument(
            "--memory",
            type=MemoryKind,
            choices=list(MemoryKind),
            default=MemoryKind.SUMMARY,
            help="what the players remember: a summary, or only the last speeches",
        )
        argument_parser.add_argument(
            "--fake",
            action="store_true",
            help="use made-up verdicts and scores, only for testing",
        )
        argument_parser.add_argument(
            "--new",
            action="store_true",
            help="forget the saved debate and start again",
        )

    async def execute(self, app_context: AppContext, arguments: Namespace) -> None:
        """
        Run the debate and print every new speech, claim and answer, then the score.

        :param app_context: Open context that builds the host
        :param arguments: The parsed arguments
        :raises AppException: when the model server fails or gives no usable answer
        """
        # Windows consoles reject some characters models write.
        if isinstance(sys.stdout, io.TextIOWrapper):
            sys.stdout.reconfigure(encoding="utf-8")
        if arguments.fake:
            logger.warning("The fact-checker, insult check and judge are fake")
        print(f"Motion: {arguments.motion}", flush=True)
        debate_host = app_context.build_debate_host(
            use_fakes=arguments.fake, memory_kind=arguments.memory
        )
        printed_turns = 0
        printed_statuses: dict[str, str] = {}
        async for state in debate_host.run(
            arguments.motion, arguments.rounds, new=arguments.new
        ):
            for turn in state["turns"][printed_turns:]:
                print(
                    f"\n=== {turn['side']}, {turn['kind']} ===\n{turn['text']}",
                    flush=True,
                )
            printed_turns = len(state["turns"])
            self._print_changed_claims(state, printed_statuses)
            if state["result"]:
                self._print_result(state)

    @staticmethod
    def _print_changed_claims(
        state: DebateState, printed_statuses: dict[str, str]
    ) -> None:
        """Print the claims that are new or were just answered."""
        for claim in state["claims"]:
            if printed_statuses.get(claim["id"]) == claim["status"]:
                continue
            printed_statuses[claim["id"]] = claim["status"]
            print(
                f"\n  [{claim['id']}, {claim['side']}] {claim['label']}, "
                f"{claim['status']}: {claim['text']}",
                flush=True,
            )
            if claim["defence"]:
                print(f"      Defence: {claim['defence']}", flush=True)

    @staticmethod
    def _print_result(state: DebateState) -> None:
        """Print the scores of both sides and the winner."""
        result = state["result"]
        print("\n=== Score ===")
        for side in ("PRO", "CON"):
            line = f"{side}: facts {result['facts'][side]:g}"
            if state["insults"][side]:
                line += f" ({state['insults'][side]} speeches with insults)"
            if result["final"]:
                line += (
                    f", judge {result['judge'][side]:g}"
                    f", final {result['final'][side]:g}"
                )
            print(line)
        print(f"Winner: {result['winner']}")
        if result.get("summary"):  # debates saved before it existed have none
            print(f"\nThe judge's summary: {result['summary']}")

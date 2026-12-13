from abc import ABC, abstractmethod
from argparse import ArgumentParser, Namespace

from arena.app_context import AppContext


class Command(ABC):
    """One subcommand of the command line, registered in `CommandLineApp`."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Name typed on the command line, in kebab-case."""

    @property
    @abstractmethod
    def help_text(self) -> str:
        """One line telling the user what the command does."""

    @abstractmethod
    def add_arguments(self, argument_parser: ArgumentParser) -> None:
        """
        Declare the command's own arguments.

        :param argument_parser: The command's parser
        """

    @abstractmethod
    async def execute(self, app_context: AppContext, arguments: Namespace) -> None:
        """
        Do the command's work, logging its summary.

        :param app_context: Open context whose services the command calls
        :param arguments: The parsed arguments
        """

from argparse import ArgumentParser, Namespace

from arena.app_context import AppContext
from arena.cli.command import Command
from arena.config.logging import get_logger

logger = get_logger(__name__)


class HealthCommand(Command):
    """`health`: check that the database and Qdrant answer."""

    @property
    def name(self) -> str:
        """Name typed on the command line."""
        return "health"

    @property
    def help_text(self) -> str:
        """One line telling the user what the command does."""
        return "Check that the database and Qdrant answer"

    def add_arguments(self, argument_parser: ArgumentParser) -> None:
        """
        Take no arguments.

        :param argument_parser: The command's parser
        """

    async def execute(self, app_context: AppContext, arguments: Namespace) -> None:
        """
        Check both stores and log the app's identity when they answer.

        :param app_context: Open context whose health service is called
        :param arguments: The parsed arguments (none)
        :raises AppException: DATABASE_UNAVAILABLE or VECTOR_STORE_UNAVAILABLE when
            a store doesn't answer
        """
        health_response_model = await app_context.build_health_service().check_health()
        logger.info(
            "{} {} is healthy: the database and Qdrant answer",
            health_response_model.name,
            health_response_model.version,
        )

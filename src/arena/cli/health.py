from argparse import ArgumentParser, Namespace

from arena.app_context import AppContext
from arena.cli.command import Command
from arena.config.logging import get_logger

logger = get_logger(__name__)


class HealthCommand(Command):
    """`health`: check that the database, Qdrant and the model server answer."""

    @property
    def name(self) -> str:
        """Name typed on the command line."""
        return "health"

    @property
    def help_text(self) -> str:
        """One line telling the user what the command does."""
        return "Check that the database, Qdrant and the model server answer"

    def add_arguments(self, argument_parser: ArgumentParser) -> None:
        """
        Take no arguments.

        :param argument_parser: The command's parser
        """

    async def execute(self, app_context: AppContext, arguments: Namespace) -> None:
        """
        Check both stores, then the model server, and log what answered.

        :param app_context: Open context whose health service is called
        :param arguments: The parsed arguments (none)
        :raises AppException: DATABASE_UNAVAILABLE or VECTOR_STORE_UNAVAILABLE when
            a store doesn't answer; EXTERNAL_SERVICE_UNREACHABLE when the model
            server doesn't
        """
        health_service = app_context.build_health_service()
        health_response_model = await health_service.check_health()
        logger.info(
            "{} {}: the database and Qdrant answer",
            health_response_model.name,
            health_response_model.version,
        )
        model_server_health_model = await health_service.check_model_server()
        logger.info(
            "The model server at {} answers, with {} models: {}",
            model_server_health_model.base_url,
            len(model_server_health_model.models),
            ", ".join(model_server_health_model.models) or "none",
        )

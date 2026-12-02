from typing import Any

from arena.exceptions.app_error_code import AppErrorCode


class AppException(Exception):
    """
    The one exception the app raises: an error code plus optional details.

    The MCP server turns it into a tool error, the command line into a one-line message
    and exit code 1.
    """

    def __init__(
        self,
        error_code: AppErrorCode,
        details: list[dict[str, Any]] | None = None,
    ) -> None:
        """
        :param error_code: What failed
        :param details: snake_case context for the caller, e.g.
            `[{"url": "..."}]`; never secrets or whole documents
        """
        super().__init__(error_code.message)
        self._error_code = error_code
        self._details = details

    @property
    def error_code(self) -> AppErrorCode:
        """What failed."""
        return self._error_code

    @property
    def details(self) -> list[dict[str, Any]] | None:
        """Context for the caller, when there is any."""
        return self._details

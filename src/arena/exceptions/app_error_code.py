from enum import Enum


class AppErrorCode(Enum):
    """
    Every error the app reports: a stable number and a message for the caller.

    An agent reads the message as the tool error and the command line prints it. Each
    feature owns a block of a thousand numbers (see the README error table). Never
    reuse a number; never renumber or delete a code once it is merged into `main`,
    since logs and results refer to them.
    """

    # 10000 generic
    INTERNAL_ERROR = (
        10000,
        "An unexpected error occurred.",
    )
    EXTERNAL_REQUEST_FAILED = (
        10001,
        "A request to an external service failed.",
    )
    EXTERNAL_REQUEST_UNAUTHORIZED = (
        10002,
        "An external service refused the credentials.",
    )
    EXTERNAL_SERVICE_UNREACHABLE = (
        10003,
        "An external service can't be reached.",
    )
    LLM_OUTPUT_INVALID = (
        10004,
        "The model's answer doesn't have the expected shape.",
    )
    DATA_FILE_WRITE_FAILED = (
        10005,
        "A data file couldn't be written.",
    )
    DATA_FILE_UNREADABLE = (
        10006,
        "A data file couldn't be read or has a line of the wrong shape.",
    )

    # 11000 database
    DATABASE_UNAVAILABLE = (
        11000,
        "The database is unavailable.",
    )
    DATABASE_QUERY_FAILED = (
        11001,
        "A database operation failed.",
    )

    # 12000 vector store
    VECTOR_STORE_UNAVAILABLE = (
        12000,
        "The vector store is unavailable.",
    )
    VECTOR_STORE_QUERY_FAILED = (
        12001,
        "A vector store operation failed.",
    )

    # 13000 web
    SEARCH_PROVIDER_REQUEST_FAILED = (
        13000,
        "The search provider couldn't complete the search.",
    )
    PAGE_URL_NOT_ALLOWED = (
        13001,
        "The page's address may not be fetched.",
    )
    PAGE_BLOCKED_BY_ROBOTS = (
        13002,
        "The site's robots.txt doesn't allow fetching this page.",
    )
    PAGE_CONTENT_UNSUPPORTED = (
        13003,
        "The page is neither HTML nor PDF, or is too large.",
    )
    PAGE_TEXT_NOT_FOUND = (
        13004,
        "No readable text was found on the page.",
    )
    WEB_CACHE_MISS_IN_FROZEN_MODE = (
        13005,
        "Frozen mode is on and the web cache has no answer for this request.",
    )
    RESEARCH_EVIDENCE_NOT_FOUND = (
        13006,
        "The research couldn't read any page for the motion.",
    )
    SEARCH_PROVIDER_NOT_CONFIGURED = (
        13007,
        "The search provider has no API key in the settings.",
    )
    FACT_CHECK_API_NOT_CONFIGURED = (
        13008,
        "The Google Fact Check Tools API has no key in the settings.",
    )
    FACT_CHECK_API_REQUEST_FAILED = (
        13009,
        "The Google Fact Check Tools API couldn't complete the search.",
    )

    # 14000 debate
    MOTION_DATASET_INVALID = (
        14000,
        "A motion dataset file is missing or unreadable, or has a bad header or row.",
    )

    def __init__(self, code: int, message: str) -> None:
        """
        :param code: Stable number logs and results refer to
        :param message: One short sentence for the caller, without internals
        """
        self._code = code
        self._message = message

    @property
    def code(self) -> int:
        """Stable number logs and results refer to."""
        return self._code

    @property
    def message(self) -> str:
        """One short sentence for the caller."""
        return self._message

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

    # 13000 debate tools
    PAGE_NOT_FOUND = (
        13000,
        "The page can't be found or read.",
    )
    DEBATE_NOT_FOUND = (
        13001,
        "There is no debate with this id.",
    )

    # 14000 claim ledger
    LEDGER_ENTRY_NOT_FOUND = (
        14000,
        "The ledger has no entry for this claim.",
    )
    LEDGER_ENTRY_EXISTS = (
        14001,
        "The ledger already has an entry for this claim; update it instead.",
    )
    LEDGER_IDEMPOTENCY_KEY_REUSED = (
        14002,
        "This idempotency key was already used for a different write.",
    )
    LEDGER_UPDATE_EMPTY = (
        14003,
        "A ledger update must change the verdict or the status.",
    )

    # 15000 RAG
    RAG_INVALID_INPUT = (
        15000,
        "The evidence input or retrieval profile could not be used.",
    )
    RAG_MODEL_UNAVAILABLE = (
        15001,
        "The local embedding or reranking model could not be loaded.",
    )

    # 16000 guardrail
    GUARDRAIL_UNAVAILABLE = (
        16000,
        "The toxicity guardrail can't run.",
    )

    # 17000 evidence checks
    QUOTE_NOT_GROUNDED = (
        17000,
        "A quote is in no source retrieved or fetched in this debate.",
    )
    QUOTE_IS_INJECTION = (
        17001,
        "A quote repeats an instruction planted in a web page, not evidence.",
    )

    # 18000 access policy
    TOOL_NOT_ALLOWED = (
        18000,
        "This role may not use this tool.",
    )
    ROLE_UNKNOWN = (
        18001,
        "The connection's role is missing or unknown.",
    )
    WRITE_TOKEN_INVALID = (
        18002,
        "The write token is missing, expired or not valid for this write.",
    )
    RESOURCE_NOT_ALLOWED = (
        18003,
        "This role may not read this resource.",
    )

    # 19000 web
    SEARCH_PROVIDER_REQUEST_FAILED = (
        19000,
        "The search provider couldn't complete the search.",
    )
    PAGE_URL_NOT_ALLOWED = (
        19001,
        "The page's address may not be fetched.",
    )
    PAGE_BLOCKED_BY_ROBOTS = (
        19002,
        "The site's robots.txt doesn't allow fetching this page.",
    )
    PAGE_CONTENT_UNSUPPORTED = (
        19003,
        "The page is neither HTML nor PDF, or is too large.",
    )
    PAGE_TEXT_NOT_FOUND = (
        19004,
        "No readable text was found on the page.",
    )
    WEB_CACHE_MISS_IN_FROZEN_MODE = (
        19005,
        "Frozen mode is on and the web cache has no answer for this request.",
    )
    RESEARCH_EVIDENCE_NOT_FOUND = (
        19006,
        "The research couldn't read any page for the motion.",
    )
    SEARCH_PROVIDER_NOT_CONFIGURED = (
        19007,
        "The search provider has no API key in the settings.",
    )
    FACT_CHECK_API_NOT_CONFIGURED = (
        19008,
        "The Google Fact Check Tools API has no key in the settings.",
    )
    FACT_CHECK_API_REQUEST_FAILED = (
        19009,
        "The Google Fact Check Tools API couldn't complete the search.",
    )
    RESEARCH_COVERAGE_EVIDENCE_NOT_FOUND = (
        19010,
        "The evidence store has no evidence for any motion of golden set G5.",
    )

    # 20000 debate
    MOTION_DATASET_INVALID = (
        20000,
        "A motion dataset file is missing or unreadable, or has a bad header or row.",
    )
    EXPERIMENT_NOT_READY = (
        20001,
        "The experiment can't start; the details say what is missing.",
    )
    EXPERIMENT_SETTINGS_CHANGED = (
        20002,
        "This folder holds an experiment with other settings; use another folder.",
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

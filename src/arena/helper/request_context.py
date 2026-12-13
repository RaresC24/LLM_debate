from contextvars import ContextVar, Token

REQUEST_TRACE_ID: ContextVar[str | None] = ContextVar("trace_id", default=None)


class RequestContext:
    """
    Values of the command or debate being run, kept in context variables so every log
    line it writes, and every task it starts, can read them.
    """

    @staticmethod
    def set_trace_id(trace_id: str) -> Token[str | None]:
        """
        Make a trace id the current one.

        :param trace_id: Trace id of the command or debate
        :return: Token that restores the previous value through `reset_trace_id`
        """
        return REQUEST_TRACE_ID.set(trace_id)

    @staticmethod
    def reset_trace_id(token: Token[str | None]) -> None:
        """
        Restore the trace id that was current before `set_trace_id`.

        :param token: Token `set_trace_id` returned
        """
        REQUEST_TRACE_ID.reset(token)

    @staticmethod
    def get_trace_id() -> str | None:
        """
        Return the current trace id; None outside a command or debate.
        """
        return REQUEST_TRACE_ID.get()

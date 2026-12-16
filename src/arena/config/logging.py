from __future__ import annotations

import json
import logging
import sys
import traceback
from typing import TYPE_CHECKING, Any

from loguru import logger

from arena.config.settings import Environment, LogLevel
from arena.helper.request_context import RequestContext

if TYPE_CHECKING:
    from loguru import Logger, Message, Record

LOG_TEXT_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss}</green> "
    "<level>{level}</level> "
    "<cyan>[trace_id={extra[trace_id]}]</cyan> "
    "<cyan>{extra[logger]}</cyan> - "
    "<level>{message}</level>"
)
LOG_MISSING_TRACE_ID = "-"
LOG_LOGURU_LEVEL_NAMES = frozenset(
    {"TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL"}
)
# Libraries that log every request or connection step at INFO.
LOG_QUIET_STDLIB_LOGGERS = ("sqlalchemy.engine", "httpx", "httpx2", "mcp", "primp")


class _InterceptHandler(logging.Handler):
    """Forward standard-library log records (MCP SDK, client libraries) to loguru."""

    def emit(self, record: logging.LogRecord) -> None:
        """
        Write a standard-library record through loguru at the same level.

        :param record: Record a standard-library logger produced
        """
        level: str | int = (
            record.levelname
            if record.levelname in LOG_LOGURU_LEVEL_NAMES
            else record.levelno
        )
        logger.bind(logger=record.name).opt(exception=record.exc_info).log(
            level, record.getMessage()
        )


class _LogRecordFormatter:
    """Add the context every log line carries, and write JSON lines."""

    @staticmethod
    def add_context(record: Record) -> None:
        """
        Add the current trace id and the logger name to a record.

        :param record: Record to complete, changed in place
        """
        record["extra"]["trace_id"] = (
            RequestContext.get_trace_id() or LOG_MISSING_TRACE_ID
        )
        record["extra"].setdefault("logger", record["name"])

    @staticmethod
    def write_json_line(message: Message) -> None:
        """
        Write one record as one JSON object on one line, for the log collector.

        :param message: Message loguru formatted, with its record
        """
        record = message.record
        payload: dict[str, Any] = {
            "timestamp": record["time"].isoformat(timespec="milliseconds"),
            "level": record["level"].name,
            "logger": record["extra"]["logger"],
            "message": record["message"],
            "trace_id": record["extra"]["trace_id"],
        }
        if record["exception"]:
            payload["exception"] = "".join(
                traceback.format_exception(*record["exception"])
            ).rstrip()
        sys.stderr.write(json.dumps(payload, ensure_ascii=False) + "\n")


def setup_logging(level: LogLevel, environment: Environment) -> None:
    """
    Send every log line, the standard library's included, through loguru to stderr.

    Logs go to stderr because stdout belongs to the MCP server's stdio transport.
    Local runs log readable text; other environments log JSON lines. Call it once at
    startup, before anything logs.

    :param level: Minimum level written
    :param environment: Where the app runs
    """
    logger.remove()
    logger.configure(patcher=_LogRecordFormatter.add_context)
    if environment is Environment.LOCAL:
        logger.add(
            sys.stderr,
            format=LOG_TEXT_FORMAT,
            level=level.value,
            backtrace=False,
            diagnose=False,
        )
    else:
        logger.add(
            _LogRecordFormatter.write_json_line,
            level=level.value,
            enqueue=True,
            backtrace=False,
            diagnose=False,
        )
    logging.basicConfig(handlers=[_InterceptHandler()], level=level.value, force=True)
    for logger_name in LOG_QUIET_STDLIB_LOGGERS:
        logging.getLogger(logger_name).setLevel(logging.WARNING)


def get_logger(name: str) -> Logger:
    """
    Return a module's logger; its lines carry the module name.

    :param name: The module's `__name__`
    :return: A loguru logger bound to that name
    """
    return logger.bind(logger=name)

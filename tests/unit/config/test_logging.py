import json
import logging
import sys
from collections.abc import Iterator

import pytest
from loguru import logger

from arena.config.logging import get_logger, setup_logging
from arena.config.settings import Environment, LogLevel
from arena.helper.request_context import RequestContext


class TestSetupLogging:
    @pytest.fixture(autouse=True)
    def restore_logging(self) -> Iterator[None]:
        yield
        logger.remove()
        logger.configure(patcher=lambda record: None)
        logger.add(sys.stderr)
        logging.basicConfig(handlers=[], force=True)

    def test_writes_json_lines_with_trace_id_to_stderr(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        setup_logging(LogLevel.INFO, Environment.TEST)
        trace_id_token = RequestContext.set_trace_id("trace-1")

        get_logger("arena.example").info("Ingested {} chunks", 3)
        logger.complete()
        RequestContext.reset_trace_id(trace_id_token)

        captured = capsys.readouterr()
        log_line = json.loads(captured.err.strip().splitlines()[-1])
        assert captured.out == ""
        assert log_line["message"] == "Ingested 3 chunks"
        assert log_line["logger"] == "arena.example"
        assert log_line["trace_id"] == "trace-1"
        assert log_line["level"] == "INFO"

    def test_forwards_standard_library_records(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        setup_logging(LogLevel.INFO, Environment.LOCAL)

        logging.getLogger("some.library").warning("Library warning")

        captured = capsys.readouterr()
        assert "some.library" in captured.err
        assert "Library warning" in captured.err
        assert captured.out == ""

    @pytest.mark.parametrize(
        "library_logger_name",
        ["httpx", "httpx2", "mcp.client.streamable_http", "primp"],
    )
    def test_drops_the_info_lines_of_chatty_libraries(
        self, capsys: pytest.CaptureFixture[str], library_logger_name: str
    ) -> None:
        setup_logging(LogLevel.INFO, Environment.LOCAL)

        logging.getLogger(library_logger_name).info("HTTP Request: POST")
        logging.getLogger(library_logger_name).warning("Library warning")

        captured_err = capsys.readouterr().err
        assert "HTTP Request: POST" not in captured_err
        assert "Library warning" in captured_err

    def test_drops_lines_below_the_level(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        setup_logging(LogLevel.WARNING, Environment.LOCAL)

        get_logger("arena.example").info("Hidden line")

        assert "Hidden line" not in capsys.readouterr().err

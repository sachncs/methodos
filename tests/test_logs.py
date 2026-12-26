"""Tests for `methodos.logs`."""

from __future__ import annotations

import io
import json
import logging
from collections.abc import Iterator

import pytest
import structlog

from methodos.logs import LoggingConfigurator, StandardErrorHandler


class TestLoggingConfigurator:
    @pytest.fixture(autouse=True)
    def restore_logging(self) -> Iterator[None]:
        root = logging.getLogger()
        handlers, level = list(root.handlers), root.level
        yield
        root.handlers, root.level = handlers, level
        structlog.reset_defaults()

    def test_json_output_renders_structlog_and_stdlib_records(self) -> None:
        stream = io.StringIO()
        LoggingConfigurator(json_output=True, stream=stream).configure()
        structlog.get_logger("methodos.test").info("graph_saved", graph_id="g1")
        logging.getLogger("third.party").warning("plain %s", "message")
        first, second = (json.loads(line) for line in stream.getvalue().splitlines())
        assert first["event"] == "graph_saved"
        assert first["graph_id"] == "g1"
        assert first["level"] == "info"
        assert first["logger"] == "methodos.test"
        assert "timestamp" in first
        assert second["event"] == "plain message"
        assert second["level"] == "warning"

    def test_console_output_and_level_filter(self) -> None:
        stream = io.StringIO()
        LoggingConfigurator(level=logging.WARNING, stream=stream).configure()
        structlog.get_logger("methodos.test").info("hidden")
        structlog.get_logger("methodos.test").warning("shown", attempt=2)
        output = stream.getvalue()
        assert "hidden" not in output
        assert "shown" in output
        assert "attempt=2" in output

    def test_bound_context_is_merged(self) -> None:
        stream = io.StringIO()
        LoggingConfigurator(json_output=True, stream=stream).configure()
        with structlog.contextvars.bound_contextvars(request_id="r-1"):
            structlog.get_logger("methodos.test").info("handled")
        assert json.loads(stream.getvalue())["request_id"] == "r-1"

    def test_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("METHODOS_LOG_LEVEL", "warning")
        monkeypatch.setenv("METHODOS_LOG_FORMAT", "json")
        configurator = LoggingConfigurator.from_env()
        assert configurator.level == logging.WARNING
        assert configurator.json_output is True
        assert LoggingConfigurator.from_env(verbose=True).level == logging.DEBUG

    def test_from_env_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("METHODOS_LOG_LEVEL", raising=False)
        monkeypatch.delenv("METHODOS_LOG_FORMAT", raising=False)
        configurator = LoggingConfigurator.from_env()
        assert configurator.level == logging.INFO
        assert configurator.json_output is False

    @pytest.mark.parametrize(
        ("name", "value", "message"),
        [
            ("METHODOS_LOG_LEVEL", "loud", "logging level name"),
            ("METHODOS_LOG_FORMAT", "xml", "'console' or 'json'"),
        ],
    )
    def test_from_env_rejects_invalid(
        self, monkeypatch: pytest.MonkeyPatch, name: str, value: str, message: str
    ) -> None:
        monkeypatch.setenv(name, value)
        with pytest.raises(ValueError, match=message):
            LoggingConfigurator.from_env()


class TestStandardErrorHandler:
    def test_follows_swapped_stderr(self, monkeypatch: pytest.MonkeyPatch) -> None:
        first, second = io.StringIO(), io.StringIO()
        handler = StandardErrorHandler()
        record = logging.LogRecord("x", logging.INFO, __file__, 1, "hello", None, None)
        monkeypatch.setattr("sys.stderr", first)
        handler.emit(record)
        monkeypatch.setattr("sys.stderr", second)
        handler.emit(record)
        assert first.getvalue() == "hello\n"
        assert second.getvalue() == "hello\n"
        handler.stream = io.StringIO()
        assert handler.stream is second

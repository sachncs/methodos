"""`MethodosTestCase`: the base class that isolates global state per test."""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest
import structlog

__all__ = ["MethodosTestCase"]


class MethodosTestCase:
    """Base for test classes that touch process-wide logging configuration.

    `LoggingConfigurator.configure()` (run by every CLI command) replaces the
    root logger's handlers and level and reconfigures structlog. Without
    isolation, a test that enables DEBUG leaks that configuration into every
    later test, for example asyncio's `Using selector` debug line.
    """

    @pytest.fixture(autouse=True)
    def isolate_logging(self) -> Iterator[None]:
        """Snapshot the root logger and structlog configuration, then restore them.

        Yields:
            Control to the test while the snapshot is held.
        """
        root = logging.getLogger()
        handlers, level = list(root.handlers), root.level
        configuration = structlog.get_config()
        structlog.contextvars.clear_contextvars()
        try:
            yield
        finally:
            root.handlers = handlers
            root.setLevel(level)
            structlog.reset_defaults()
            structlog.configure(**configuration)
            structlog.contextvars.clear_contextvars()

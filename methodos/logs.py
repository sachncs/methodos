"""Structured logging configuration shared by the CLI, service and library.

Every module logs through `structlog.get_logger(__name__)`. Standard-library
records (from uvicorn, litellm, or legacy `logging` calls) pass through the
same processor chain, so all output is either key-value console text or one
JSON object per line.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from typing import TextIO

import structlog
from structlog.typing import Processor

__all__ = [
    "LoggingConfigurator",
    "StandardErrorHandler",
]


class StandardErrorHandler(logging.StreamHandler):  # type: ignore[type-arg]
    """Stream handler that always writes to the current `sys.stderr`.

    Resolving the stream per record keeps logging working when `sys.stderr`
    is swapped and later closed (test runners, CLI runners, daemons).
    """

    @property
    def stream(self) -> TextIO:
        """Return the interpreter's current standard error stream."""
        return sys.stderr

    @stream.setter
    def stream(self, value: TextIO) -> None:
        """Ignore assignment; the stream is always resolved dynamically."""


@dataclass(slots=True, kw_only=True)
class LoggingConfigurator:
    """Configures structlog and the standard-library root logger together.

    Attributes:
        level: Minimum level for emitted records.
        json_output: Render one JSON object per line instead of console text.
        stream: Destination stream; defaults to the current standard error.
    """

    level: int = logging.INFO
    json_output: bool = False
    stream: TextIO | None = None

    LEVEL_VARIABLE = "METHODOS_LOG_LEVEL"
    FORMAT_VARIABLE = "METHODOS_LOG_FORMAT"

    @classmethod
    def from_env(cls, *, verbose: bool = False) -> LoggingConfigurator:
        """Build a configurator from `METHODOS_LOG_LEVEL` and `METHODOS_LOG_FORMAT`.

        Args:
            verbose: Force DEBUG regardless of the environment.

        Returns:
            The configurator; call `configure()` to apply it.

        Raises:
            ValueError: If either variable holds an unsupported value.
        """
        level_name = os.environ.get(cls.LEVEL_VARIABLE, "INFO").strip().upper()
        level = logging.getLevelNamesMapping().get(level_name)
        if level is None:
            raise ValueError(f"{cls.LEVEL_VARIABLE} must be a logging level name")
        output = os.environ.get(cls.FORMAT_VARIABLE, "console").strip().lower()
        if output not in {"console", "json"}:
            raise ValueError(f"{cls.FORMAT_VARIABLE} must be 'console' or 'json'")
        return cls(level=logging.DEBUG if verbose else level, json_output=output == "json")

    def shared_processors(self) -> list[Processor]:
        """Return processors applied to both structlog and stdlib records."""
        return [
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
        ]

    def renderer(self) -> Processor:
        """Return the final renderer for the configured output format."""
        if self.json_output:
            return structlog.processors.JSONRenderer(sort_keys=True)
        return structlog.dev.ConsoleRenderer(colors=False)

    def configure(self) -> None:
        """Install the processor chain and a single root handler."""
        shared = self.shared_processors()
        structlog.configure(
            processors=[
                structlog.stdlib.filter_by_level,
                *shared,
                structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
            ],
            logger_factory=structlog.stdlib.LoggerFactory(),
            wrapper_class=structlog.stdlib.BoundLogger,
            cache_logger_on_first_use=False,
        )
        formatter = structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=shared,
            processors=[
                structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                self.renderer(),
            ],
        )
        handler: logging.Handler = (
            logging.StreamHandler(self.stream) if self.stream else StandardErrorHandler()
        )
        handler.setFormatter(formatter)
        root = logging.getLogger()
        root.handlers = [handler]
        root.setLevel(self.level)

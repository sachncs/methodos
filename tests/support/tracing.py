"""`TracingTestCase`: records OpenTelemetry spans emitted during a test."""

from __future__ import annotations

from collections.abc import Iterator
from typing import ClassVar

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from tests.support.base import MethodosTestCase

__all__ = ["TracingTestCase"]


class TracingTestCase(MethodosTestCase):
    """Base for tests that assert on finished spans.

    OpenTelemetry accepts one global tracer provider per process, so the
    first test installs an SDK provider with an in-memory exporter and every
    test clears that exporter before it runs.
    """

    EXPORTER: ClassVar[InMemorySpanExporter] = InMemorySpanExporter()
    PROVIDER: ClassVar[TracerProvider | None] = None

    @classmethod
    def install_provider(cls) -> None:
        """Install the recording provider once per process."""
        if TracingTestCase.PROVIDER is None:
            provider = TracerProvider()
            provider.add_span_processor(SimpleSpanProcessor(cls.EXPORTER))
            trace.set_tracer_provider(provider)
            TracingTestCase.PROVIDER = provider

    @pytest.fixture
    def spans(self) -> Iterator[InMemorySpanExporter]:
        """Return the exporter holding the spans finished during the test.

        Yields:
            The cleared in-memory exporter.
        """
        self.install_provider()
        self.EXPORTER.clear()
        yield self.EXPORTER
        self.EXPORTER.clear()

    @staticmethod
    def named(exporter: InMemorySpanExporter, name: str) -> list[ReadableSpan]:
        """Return the finished spans called `name`, oldest first."""
        return [span for span in exporter.get_finished_spans() if span.name == name]

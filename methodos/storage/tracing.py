"""OpenTelemetry spans around storage operations.

Every backend wraps its public graph operations in `StorageTracer.span`, so a
trace shows which backend served a request, for which graph, and whether the
operation succeeded or which error it raised. Without a configured
OpenTelemetry SDK the spans are no-ops.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from opentelemetry import trace
from opentelemetry.trace import Span

__all__ = ["StorageTracer"]

storage_tracer = trace.get_tracer("methodos.storage")


@dataclass(frozen=True, slots=True)
class StorageTracer:
    """Opens `methodos.storage.<operation>` spans for one backend.

    Attributes:
        backend: Backend name recorded on every span (`sqlite`, `postgres`, ...).
    """

    backend: str

    @contextmanager
    def span(self, operation: str, *, graph_id: str | None = None) -> Iterator[Span]:
        """Trace one storage operation and record its outcome.

        Args:
            operation: Operation name, for example `load_graph`.
            graph_id: Graph the operation touches, if any.

        Yields:
            The active span.
        """
        with storage_tracer.start_as_current_span(f"methodos.storage.{operation}") as span:
            span.set_attribute("methodos.storage.backend", self.backend)
            if graph_id is not None:
                span.set_attribute("methodos.graph_id", graph_id)
            try:
                yield span
            except BaseException as exc:
                span.set_attribute("methodos.outcome", type(exc).__name__)
                raise
            span.set_attribute("methodos.outcome", "ok")

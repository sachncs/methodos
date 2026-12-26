"""Tests for `methodos.storage.tracing` spans around backend operations."""

from __future__ import annotations

from pathlib import Path

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from methodos.domain.schema import ProceduralGraph
from methodos.storage import FilesystemRepository, GraphRevisionConflictError, SQLiteRepository
from tests.support.tracing import TracingTestCase


class TestStorageSpans(TracingTestCase):
    async def test_sqlite_operations_record_backend_graph_and_outcome(
        self, tmp_path: Path, spans: InMemorySpanExporter
    ) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "graphs.db")
        await repo.create_graph(ProceduralGraph(id="g1"))
        with pytest.raises(FileNotFoundError):
            await repo.load_graph("missing")

        (created,) = self.named(spans, "methodos.storage.create_graph")
        assert dict(created.attributes or {}) == {
            "methodos.storage.backend": "sqlite",
            "methodos.graph_id": "g1",
            "methodos.outcome": "ok",
        }
        (missing,) = self.named(spans, "methodos.storage.load_graph")
        assert (missing.attributes or {})["methodos.outcome"] == "FileNotFoundError"

    async def test_backup_spans_have_no_graph(
        self, tmp_path: Path, spans: InMemorySpanExporter
    ) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "graphs.db")
        await repo.backup_to(tmp_path / "backup.db")
        (backup,) = self.named(spans, "methodos.storage.backup_to")
        assert dict(backup.attributes or {}) == {
            "methodos.storage.backend": "sqlite",
            "methodos.outcome": "ok",
        }

    async def test_filesystem_conflict_is_the_outcome(
        self, tmp_path: Path, spans: InMemorySpanExporter
    ) -> None:
        repo = FilesystemRepository(root=tmp_path)
        await repo.create_graph(ProceduralGraph(id="g1"))
        with pytest.raises(GraphRevisionConflictError):
            await repo.save_graph_if_revision(ProceduralGraph(id="g1"), expected_revision=7)
        (conflict,) = self.named(spans, "methodos.storage.save_graph_if_revision")
        assert (conflict.attributes or {})["methodos.storage.backend"] == "filesystem"
        assert (conflict.attributes or {})["methodos.outcome"] == "GraphRevisionConflictError"

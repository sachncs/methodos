"""Tests for `scripts/sqlite_restore_drill.py`."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from methodos.domain.schema import ProceduralGraph
from methodos.storage import SQLiteRepository
from scripts.sqlite_restore_drill import SqliteRestoreDrill


class TestSqliteRestoreDrill:
    def test_seed_then_drill(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        source = tmp_path / "drill.db"
        drill = SqliteRestoreDrill.from_argv([str(source), "--graph-id", "canary", "--seed"])
        assert drill.run() == 0
        assert "restore drill passed" in capsys.readouterr().out
        graph = asyncio.run(SQLiteRepository(db_path=source).load_graph("canary"))
        assert graph.terminal_ids == {"start"}

    def test_existing_database(self, tmp_path: Path) -> None:
        source = tmp_path / "existing.db"
        asyncio.run(SQLiteRepository(db_path=source).save_graph(ProceduralGraph(id="kept")))
        assert SqliteRestoreDrill(source=source, graph_id="kept").run() == 0

    def test_missing_source(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="not found"):
            SqliteRestoreDrill(source=tmp_path / "absent.db").run()

    def test_missing_graph_fails(self, tmp_path: Path) -> None:
        source = tmp_path / "empty.db"
        asyncio.run(SQLiteRepository(db_path=source).save_graph(ProceduralGraph(id="other")))
        with pytest.raises(FileNotFoundError):
            SqliteRestoreDrill(source=source, graph_id="absent").run()

    def test_seed_requires_graph_id(self, tmp_path: Path) -> None:
        with pytest.raises(SystemExit):
            SqliteRestoreDrill.from_argv([str(tmp_path / "x.db"), "--seed"])

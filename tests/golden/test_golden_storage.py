"""Golden snapshots of persisted records: file layout, SQL schema and rows."""

from __future__ import annotations

import asyncio
import contextlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from syrupy.assertion import SnapshotAssertion

from methodos.domain.schema import Attribute, Edge, Node, ProceduralGraph, Relation
from methodos.jobs import SQLiteEvolutionJobStore
from methodos.llm import SQLiteCircuitBreaker, SQLiteTokenBudget
from methodos.storage import (
    EvolutionEvent,
    FilesystemRepository,
    SQLiteRepository,
    Task,
    Trajectory,
)
from tests.golden.normalizer import GoldenNormalizer


class GoldenStorageDump:
    """Dumps persisted state into a normalized, comparable structure."""

    def __init__(self, root: Path) -> None:
        """Initialize the dumper for files under `root`."""
        self.root = root
        self.normalizer = GoldenNormalizer(temp_root=str(root))

    def files(self) -> dict[str, Any]:
        """Return every file below the root with parsed or raw contents."""
        layout: dict[str, Any] = {}
        for path in sorted(self.root.rglob("*")):
            if not path.is_file() or path.suffix in {".db", ".db-wal", ".db-shm"}:
                continue
            relative = self.normalizer.text(str(path.relative_to(self.root)))
            text = path.read_text()
            if path.suffix == ".json":
                layout[relative] = self.normalizer.value(json.loads(text))
            elif path.suffix == ".jsonl":
                layout[relative] = [
                    self.normalizer.value(json.loads(line)) for line in text.splitlines()
                ]
            else:
                layout[relative] = self.normalizer.text(text)
        return layout

    def database(self, path: Path) -> dict[str, Any]:
        """Return schema SQL and all rows of every table in a SQLite file."""
        connection = sqlite3.connect(path)
        try:
            tables = connection.execute(
                "SELECT name, sql FROM sqlite_master WHERE type='table' ORDER BY name"
            ).fetchall()
            indexes = connection.execute(
                "SELECT name, sql FROM sqlite_master WHERE type='index' AND sql IS NOT NULL"
                " ORDER BY name"
            ).fetchall()
            dump: dict[str, Any] = {
                "user_version": connection.execute("PRAGMA user_version").fetchone()[0],
                "indexes": dict(indexes),
                "tables": {},
            }
            for name, sql in tables:
                cursor = connection.execute(f'SELECT * FROM "{name}"')
                columns = [column[0] for column in cursor.description]
                rows = [
                    self.normalizer.value(self.decode_row(dict(zip(columns, row, strict=True))))
                    for row in cursor.fetchall()
                ]
                rows.sort(key=self.row_key)
                dump["tables"][name] = {"sql": sql, "rows": rows}
            return dump
        finally:
            connection.close()

    @staticmethod
    def row_key(row: dict[str, Any]) -> str:
        """Return a stable sort key for a decoded row."""
        return json.dumps(row, sort_keys=True, default=str)

    @staticmethod
    def decode_row(row: dict[str, Any]) -> dict[str, Any]:
        """Parse JSON-encoded columns and mask float timestamps."""
        decoded: dict[str, Any] = {}
        for name, value in row.items():
            if isinstance(value, str) and value[:1] in "{[":
                with contextlib.suppress(ValueError):
                    value = json.loads(value)
            if isinstance(value, float) and value > 1_000_000_000:
                value = "<time>"
            decoded[name] = value
        return decoded


class GoldenStorageScenario:
    """A fixed sequence of repository operations shared by every backend."""

    @staticmethod
    def graph(revision: int = 0) -> ProceduralGraph:
        """Return the scenario graph."""
        return ProceduralGraph(
            id="golden",
            nodes={
                "start": Node(id="start"),
                "search": Node(id="search", description="look it up"),
                "answer": Node(id="answer"),
            },
            edges=[
                Edge(
                    src="start",
                    dst="search",
                    relation=Relation.LEADS_TO,
                    attribute=Attribute(
                        condition="facts needed", guidance="be narrow", pitfalls="be vague"
                    ),
                )
            ],
            terminal_ids={"answer"},
            metadata={"owner": "golden"},
            revision=revision,
        )

    @classmethod
    async def run(cls, repo: FilesystemRepository | SQLiteRepository) -> None:
        """Apply the scenario to `repo`."""
        await repo.create_graph(cls.graph())
        await repo.snapshot_if_revision("golden", "v1", expected_revision=0)
        await repo.save_graph_if_revision(cls.graph(), expected_revision=0)
        trajectory = Trajectory(
            task=Task(query="who?", expected="me"),
            steps=(("search", "found"), ("answer", "me")),
            score=1.0,
        )
        await repo.append_trajectory("golden", "train", trajectory)
        await repo.append_trajectory("golden", "val", trajectory)
        await repo.append_evolution_event(
            EvolutionEvent(
                graph_id="golden",
                round_index=0,
                outcome="accepted",
                current_score=0.5,
                candidate_score=0.75,
                edit_count=2,
                created_at=1_700_000_000.0,
            )
        )

    @staticmethod
    async def run_jobs(store: SQLiteEvolutionJobStore) -> None:
        """Create, claim and finish jobs in `store`."""
        job = await store.create_or_get(
            graph_id="golden", k_rounds=2, idempotency_key="key-1", tenant_id="acme"
        )
        await store.create_or_get(graph_id="other", k_rounds=1, idempotency_key=None)
        claimed = await store.claim_next(lease_seconds=60)
        assert claimed is not None
        await store.update(
            job.job_id, status="succeeded", detail="done", lease_token=claimed.lease_token
        )

    @staticmethod
    async def read(repo: SQLiteRepository, split: str) -> list[dict[str, Any]]:
        """Read back trajectories of `split` as plain data."""
        return [
            {"query": item.task.query, "steps": list(item.steps), "score": item.score}
            async for item in repo.read_trajectories("golden", split)
        ]


class TestGoldenStorage:
    """Persisted formats must not change during refactoring."""

    def test_filesystem_layout(self, tmp_path: Path, snapshot: SnapshotAssertion) -> None:
        repo = FilesystemRepository(root=tmp_path / "fs")
        asyncio.run(GoldenStorageScenario.run(repo))
        assert GoldenStorageDump(tmp_path / "fs").files() == snapshot

    def test_sqlite_records(self, tmp_path: Path, snapshot: SnapshotAssertion) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "graphs.db")
        asyncio.run(GoldenStorageScenario.run(repo))
        asyncio.run(repo.consume_rate_limit("tenant:key", 5))
        assert GoldenStorageDump(tmp_path).database(tmp_path / "graphs.db") == snapshot

    def test_job_records(self, tmp_path: Path, snapshot: SnapshotAssertion) -> None:
        store = SQLiteEvolutionJobStore(tmp_path / "jobs.db")
        asyncio.run(GoldenStorageScenario.run_jobs(store))
        assert GoldenStorageDump(tmp_path).database(tmp_path / "jobs.db") == snapshot

    def test_budget_and_breaker_records(self, tmp_path: Path, snapshot: SnapshotAssertion) -> None:
        budget = SQLiteTokenBudget(
            database_path=tmp_path / "control.db",
            key="tenant-a",
            max_total_tokens=10_000,
            max_input_tokens=5_000,
        )
        budget.reserve(system="system prompt", user="user prompt", output_tokens=100)
        breaker = SQLiteCircuitBreaker(
            database_path=tmp_path / "control.db", key="provider", failure_threshold=2
        )
        asyncio.run(breaker.record_failure_async())
        asyncio.run(breaker.record_failure_async())
        assert GoldenStorageDump(tmp_path).database(tmp_path / "control.db") == snapshot

    @pytest.mark.parametrize("split", ["train", "val"])
    def test_trajectory_round_trip(
        self, tmp_path: Path, split: str, snapshot: SnapshotAssertion
    ) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "graphs.db")
        asyncio.run(GoldenStorageScenario.run(repo))

        assert asyncio.run(GoldenStorageScenario.read(repo, split)) == snapshot

"""Tests for `methodos.storage.sqlite`."""

from __future__ import annotations

import asyncio
import multiprocessing
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from methodos.domain.schema import Node, ProceduralGraph
from methodos.storage import (
    BackupStore,
    CorruptRecordError,
    EvolutionEvent,
    GraphAlreadyExistsError,
    GraphRevisionConflictError,
    SQLiteRepository,
)
from tests.storage.support import StorageSamples


class CrossProcessCasWorker:
    """Child-process entry point for the cross-process compare-and-swap test.

    The entry point is a static method of a top-level class so that it
    pickles under the macOS `spawn` start method.
    """

    @staticmethod
    def run(database_path: str, barrier: Any, results: Any) -> None:
        """Attempt one compare-and-swap update and report the outcome."""
        try:
            asyncio.run(CrossProcessCasWorker.attempt(database_path, barrier, results))
        except Exception as exc:  # pragma: no cover - failure diagnostics from child process
            results.put(f"error:{type(exc).__name__}:{exc}")

    @staticmethod
    async def attempt(database_path: str, barrier: Any, results: Any) -> None:
        """Load the shared graph, wait for every worker, then race the update."""
        repository = SQLiteRepository(db_path=Path(database_path))
        graph = await repository.load_graph("shared")
        barrier.wait(timeout=15)
        try:
            await repository.save_graph_if_revision(graph, expected_revision=0)
        except GraphRevisionConflictError:
            results.put("conflict")
        except Exception as exc:  # pragma: no cover - failure diagnostics from child process
            results.put(f"error:{type(exc).__name__}:{exc}")
        else:
            results.put("success")


class TestSQLiteRepository:
    async def test_new_rate_limit_bucket_expires_ended_windows(self, tmp_path: Path) -> None:
        database = tmp_path / "rate-limit.db"
        repository = SQLiteRepository(db_path=database)
        await repository.consume_rate_limit("stale", 1)
        await repository.consume_rate_limit("live", 1)
        with sqlite3.connect(database) as connection:
            connection.execute("UPDATE rate_limits SET window_started = 0 WHERE key = 'stale'")

        await repository.consume_rate_limit("live", 5)
        with sqlite3.connect(database) as connection:
            keys = {row[0] for row in connection.execute("SELECT key FROM rate_limits")}
        assert keys == {"stale", "live"}, "updating an existing bucket sweeps nothing"

        await repository.consume_rate_limit("fresh", 1)
        with sqlite3.connect(database) as connection:
            keys = {row[0] for row in connection.execute("SELECT key FROM rate_limits")}
        assert keys == {"live", "fresh"}

    async def test_rate_limit_is_shared_across_repository_instances(
        self,
        tmp_path: Path,
    ) -> None:
        database = tmp_path / "rate-limit.db"
        first = SQLiteRepository(db_path=database)
        second = SQLiteRepository(db_path=database)

        allowed, retry_after = await first.consume_rate_limit("shared", 1)
        assert allowed
        assert 1 <= retry_after <= 60
        allowed, retry_after = await second.consume_rate_limit("shared", 1)
        assert not allowed
        assert 1 <= retry_after <= 60

        with sqlite3.connect(database) as connection:
            connection.execute(
                "UPDATE rate_limits SET window_started = ? WHERE key = ?",
                (0.0, "shared"),
            )
        allowed, retry_after = await first.consume_rate_limit("shared", 1)
        assert allowed
        assert 1 <= retry_after <= 60

    async def test_rate_limit_concurrent_consumers_are_atomic(self, tmp_path: Path) -> None:
        database = tmp_path / "concurrent-rate-limit.db"
        repositories = [SQLiteRepository(db_path=database) for _ in range(4)]
        outcomes = await asyncio.gather(
            *(
                repository.consume_rate_limit("atomic", 1)
                for repository in repositories
                for _ in range(4)
            )
        )
        assert sum(allowed for allowed, _ in outcomes) == 1

    async def test_rate_limit_validates_inputs(self, tmp_path: Path) -> None:
        repository = SQLiteRepository(db_path=tmp_path / "rate-limit-validation.db")
        with pytest.raises(ValueError, match="key must not be empty"):
            await repository.consume_rate_limit("", 1)
        with pytest.raises(ValueError, match="limit must be positive"):
            await repository.consume_rate_limit("key", 0)

    async def test_concurrent_readers_and_cas_writers_are_safe(self, tmp_path: Path) -> None:
        repository = SQLiteRepository(db_path=tmp_path / "concurrent.db")
        graph = StorageSamples.graph("concurrent")
        await repository.save_graph(graph)

        readers = await asyncio.gather(*(repository.load_graph("concurrent") for _ in range(32)))
        assert all(reader.id == "concurrent" for reader in readers)

        outcomes = await asyncio.gather(
            *(
                repository.save_graph_if_revision(
                    graph.model_copy(update={"metadata": {"writer": index}}),
                    expected_revision=0,
                )
                for index in range(8)
            ),
            return_exceptions=True,
        )
        successes = [outcome for outcome in outcomes if isinstance(outcome, ProceduralGraph)]
        conflicts = [
            outcome for outcome in outcomes if isinstance(outcome, GraphRevisionConflictError)
        ]
        assert len(successes) == 1
        assert len(conflicts) == 7

    async def test_independent_repository_instances_share_cas_conflicts(
        self,
        tmp_path: Path,
    ) -> None:
        database = tmp_path / "independent-repositories.db"
        repositories = [SQLiteRepository(db_path=database) for _ in range(8)]
        graph = StorageSamples.graph("independent")
        await repositories[0].save_graph(graph)

        outcomes = await asyncio.gather(
            *(
                repository.save_graph_if_revision(
                    graph.model_copy(update={"metadata": {"writer": index}}),
                    expected_revision=0,
                )
                for index, repository in enumerate(repositories)
            ),
            return_exceptions=True,
        )
        assert sum(isinstance(outcome, ProceduralGraph) for outcome in outcomes) == 1
        assert sum(isinstance(outcome, GraphRevisionConflictError) for outcome in outcomes) == 7
        assert (await repositories[0].load_graph("independent")).revision == 1

    """SQLiteRepository: WAL, FK, indices, round-trips."""

    async def test_save_and_load_round_trip(self, tmp_path: Path) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "test.db")
        graph = StorageSamples.graph("g1")
        await repo.save_graph(graph)
        loaded = await repo.load_graph("g1")
        assert loaded == graph

    async def test_load_missing_raises(self, tmp_path: Path) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "test.db")
        with pytest.raises(FileNotFoundError, match="not found"):
            await repo.load_graph("nope")

    async def test_corrupt_graph_record_raises_stable_error(self, tmp_path: Path) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "test.db")
        with sqlite3.connect(tmp_path / "test.db") as connection:
            connection.execute(
                "INSERT INTO graphs (id, schema_version, body, updated_at) VALUES (?, ?, ?, ?)",
                ("bad", 1, "{not-json", 0.0),
            )
        with pytest.raises(CorruptRecordError, match="corrupt SQLite"):
            await repo.load_graph("bad")

    async def test_save_overwrites(self, tmp_path: Path) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "test.db")
        await repo.save_graph(StorageSamples.graph("g"))
        # Re-saving the same graph updates the body in place; the row
        # is preserved (no DELETE+INSERT side effects).
        updated = ProceduralGraph(
            id="g",
            nodes={"answer": Node(id="answer")},
            terminal_ids={"answer"},
        )
        await repo.save_graph(updated)
        loaded = await repo.load_graph("g")
        assert loaded.id == "g"
        assert "answer" in loaded.nodes
        assert "start" not in loaded.nodes

    async def test_create_rejects_duplicate(self, tmp_path: Path) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "test.db")
        await repo.create_graph(StorageSamples.graph("g"))
        with pytest.raises(GraphAlreadyExistsError):
            await repo.create_graph(StorageSamples.graph("g"))

    async def test_compare_and_swap_updates_revision(self, tmp_path: Path) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "test.db")
        await repo.save_graph(StorageSamples.graph("g"))
        updated = StorageSamples.graph("g")
        updated.nodes["answer"].description = "updated"
        result = await repo.save_graph_if_revision(updated, expected_revision=0)
        assert result.revision == 1
        assert (await repo.load_graph("g")).revision == 1
        with pytest.raises(GraphRevisionConflictError):
            await repo.save_graph_if_revision(StorageSamples.graph("g"), expected_revision=0)

    async def test_compare_and_swap_serializes_independent_processes(
        self,
        tmp_path: Path,
    ) -> None:
        database_path = tmp_path / "cross-process.db"
        repo = SQLiteRepository(db_path=database_path)
        await repo.save_graph(StorageSamples.graph("shared"))

        context = multiprocessing.get_context("spawn")
        barrier = context.Barrier(4)
        results = context.Queue()
        processes = [
            context.Process(
                target=CrossProcessCasWorker.run,
                args=(str(database_path), barrier, results),
            )
            for _ in range(4)
        ]
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=20)

        assert all(not process.is_alive() for process in processes)
        assert all(process.exitcode == 0 for process in processes)
        outcomes = [results.get(timeout=2) for _ in processes]
        assert outcomes.count("success") == 1
        assert outcomes.count("conflict") == 3
        assert all(outcome in {"success", "conflict"} for outcome in outcomes)
        assert (await repo.load_graph("shared")).revision == 1

    async def test_compare_and_swap_missing_graph(self, tmp_path: Path) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "test.db")
        with pytest.raises(FileNotFoundError):
            await repo.save_graph_if_revision(StorageSamples.graph("missing"), expected_revision=0)

    async def test_snapshot(self, tmp_path: Path) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "test.db")
        await repo.save_graph(StorageSamples.graph("g"))
        await repo.snapshot("g", "v1")
        # Re-saving the graph should not affect the snapshot.
        await repo.save_graph(StorageSamples.graph("g"))
        # Load snapshot via direct SQL to verify.
        with sqlite3.connect(tmp_path / "test.db") as conn:
            row = conn.execute(
                "SELECT body FROM snapshots WHERE graph_id = ? AND tag = ?",
                ("g", "v1"),
            ).fetchone()
            assert row is not None

    async def test_snapshot_missing_raises(self, tmp_path: Path) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "test.db")
        with pytest.raises(FileNotFoundError):
            await repo.snapshot("nope", "v1")

    async def test_snapshot_rejects_unsafe_tag(self, tmp_path: Path) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "test.db")
        await repo.save_graph(StorageSamples.graph("g"))

        with pytest.raises(ValueError, match="invalid tag"):
            await repo.snapshot("g", "../escape")

    async def test_snapshot_if_revision_guards_write(self, tmp_path: Path) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "test.db")
        await repo.save_graph(StorageSamples.graph("g"))

        await repo.snapshot_if_revision("g", "release-1", expected_revision=0)

        with pytest.raises(GraphRevisionConflictError):
            await repo.snapshot_if_revision("g", "release-2", expected_revision=1)
        with sqlite3.connect(tmp_path / "test.db") as conn:
            assert (
                conn.execute(
                    "SELECT 1 FROM snapshots WHERE graph_id = ? AND tag = ?",
                    ("g", "release-2"),
                ).fetchone()
                is None
            )

    async def test_restore_snapshot_advances_revision(self, tmp_path: Path) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "test.db")
        await repo.save_graph(StorageSamples.graph("g"))
        await repo.snapshot("g", "v1")
        changed = StorageSamples.graph("g")
        changed.nodes["start"].description = "changed"
        await repo.save_graph(changed)

        restored = await repo.restore_snapshot("g", "v1", expected_revision=1)

        assert restored.revision == 2
        assert restored.nodes["start"].description == ""

    async def test_restore_snapshot_rejects_stale_revision(self, tmp_path: Path) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "test.db")
        await repo.save_graph(StorageSamples.graph("g"))
        await repo.snapshot("g", "v1")
        with pytest.raises(GraphRevisionConflictError):
            await repo.restore_snapshot("g", "v1", expected_revision=1)

    async def test_append_and_read_trajectories(self, tmp_path: Path) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "test.db")
        await repo.save_graph(StorageSamples.graph("g"))
        await repo.append_trajectory("g", "train", StorageSamples.trajectory("q1"))
        await repo.append_trajectory("g", "train", StorageSamples.trajectory("q2", 0.3))
        trajectories = [t async for t in repo.read_trajectories("g", "train")]
        assert len(trajectories) == 2
        assert [t.task.query for t in trajectories] == ["q1", "q2"]

    async def test_evolution_events_round_trip(self, tmp_path: Path) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "test.db")
        await repo.save_graph(StorageSamples.graph("g"))
        event = EvolutionEvent("g", 1, "rejected_score", 1.0, 0.5, 1, 1.0)
        await repo.append_evolution_event(event)
        events = [item async for item in repo.read_evolution_events("g")]
        assert events == [event]

    async def test_trajectories_ordered_by_timestamp(
        self,
        tmp_path: Path,
    ) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "test.db")
        await repo.save_graph(StorageSamples.graph("g"))
        for i in range(3):
            await repo.append_trajectory(
                "g",
                "train",
                StorageSamples.trajectory(f"q{i}"),
            )
        trajectories = [t async for t in repo.read_trajectories("g", "train")]
        assert [t.task.query for t in trajectories] == ["q0", "q1", "q2"]

    async def test_read_trajectories_filtered_by_split(
        self,
        tmp_path: Path,
    ) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "test.db")
        await repo.save_graph(StorageSamples.graph("g"))
        await repo.append_trajectory("g", "train", StorageSamples.trajectory("t"))
        await repo.append_trajectory("g", "val", StorageSamples.trajectory("v"))
        train = [t async for t in repo.read_trajectories("g", "train")]
        val = [t async for t in repo.read_trajectories("g", "val")]
        assert len(train) == 1
        assert len(val) == 1

    async def test_fk_cascade_delete_trajectories(
        self,
        tmp_path: Path,
    ) -> None:
        """Deleting a graph cascades to its trajectories via FK."""
        repo = SQLiteRepository(db_path=tmp_path / "test.db")
        await repo.save_graph(StorageSamples.graph("g"))
        await repo.append_trajectory("g", "train", StorageSamples.trajectory("q"))
        # Manually delete the graph row; trajectories should cascade.
        with sqlite3.connect(tmp_path / "test.db") as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("DELETE FROM graphs WHERE id = 'g'")
            conn.commit()
            count = conn.execute(
                "SELECT COUNT(*) FROM trajectories WHERE graph_id = 'g'"
            ).fetchone()[0]
            assert count == 0

    async def test_wal_mode_active(self, tmp_path: Path) -> None:
        """Verify journal_mode is WAL after init."""
        SQLiteRepository(db_path=tmp_path / "test.db")
        with sqlite3.connect(tmp_path / "test.db") as conn:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            assert mode.lower() == "wal"

    async def test_index_on_trajectories(self, tmp_path: Path) -> None:
        """Verify the (graph_id, split, ts) index exists."""
        SQLiteRepository(db_path=tmp_path / "test.db")
        with sqlite3.connect(tmp_path / "test.db") as conn:
            indices = conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND name LIKE 'idx_%'"
            ).fetchall()
            index_names = {row[0] for row in indices}
            assert "idx_trajectories_graph_split" in index_names
            assert "idx_rejection_graph_ts" in index_names

    async def test_schema_version_recorded(self, tmp_path: Path) -> None:
        """After init, schema_meta contains version 1."""
        SQLiteRepository(db_path=tmp_path / "test.db")
        with sqlite3.connect(tmp_path / "test.db") as conn:
            row = conn.execute("SELECT version FROM schema_meta").fetchone()
            assert row[0] == 1

    async def test_backup_is_integrity_checked_and_loadable(self, tmp_path: Path) -> None:
        source_path = tmp_path / "source.db"
        backup_path = tmp_path / "backups" / "methodos.db"
        repository = SQLiteRepository(db_path=source_path)
        await repository.save_graph(StorageSamples.graph("backup-graph"))
        assert isinstance(repository, BackupStore)
        await repository.backup_to(backup_path)
        await repository.verify_backup(backup_path)
        restored = SQLiteRepository(db_path=backup_path)
        assert (await restored.load_graph("backup-graph")).id == "backup-graph"

    async def test_backup_rejects_source_path(self, tmp_path: Path) -> None:
        repository = SQLiteRepository(db_path=tmp_path / "source.db")
        with pytest.raises(ValueError, match="differ from the source"):
            await repository.backup_to(repository.db_path)

    async def test_verify_backup_rejects_missing_file(self, tmp_path: Path) -> None:
        repository = SQLiteRepository(db_path=tmp_path / "source.db")
        with pytest.raises(FileNotFoundError, match="backup database not found"):
            await repository.verify_backup(tmp_path / "missing.db")

    async def test_verify_backup_rejects_unsupported_schema(self, tmp_path: Path) -> None:
        path = tmp_path / "unsupported.db"
        with sqlite3.connect(path) as database:
            database.execute("CREATE TABLE schema_meta (version INTEGER PRIMARY KEY)")
            database.execute("INSERT INTO schema_meta (version) VALUES (99)")
        repository = SQLiteRepository(db_path=tmp_path / "source.db")
        with pytest.raises(RuntimeError, match="unsupported backup schema version"):
            await repository.verify_backup(path)

    async def test_verify_backup_rejects_incomplete_schema(self, tmp_path: Path) -> None:
        path = tmp_path / "incomplete.db"
        with sqlite3.connect(path) as database:
            database.execute("CREATE TABLE schema_meta (version INTEGER PRIMARY KEY)")
            database.execute("INSERT INTO schema_meta (version) VALUES (1)")
        repository = SQLiteRepository(db_path=tmp_path / "source.db")
        with pytest.raises(RuntimeError, match="missing required tables"):
            await repository.verify_backup(path)

    async def test_restore_backup_to_creates_new_verified_database(self, tmp_path: Path) -> None:
        source_path = tmp_path / "source.db"
        backup_path = tmp_path / "backup.db"
        restored_path = tmp_path / "recovered" / "methodos.db"
        repository = SQLiteRepository(db_path=source_path)
        await repository.save_graph(StorageSamples.graph("recovery-graph"))
        await repository.backup_to(backup_path)

        await repository.restore_backup_to(backup_path, restored_path)

        restored = SQLiteRepository(db_path=restored_path)
        assert (await restored.load_graph("recovery-graph")).id == "recovery-graph"

    async def test_restore_backup_to_rejects_existing_destination(self, tmp_path: Path) -> None:
        repository = SQLiteRepository(db_path=tmp_path / "source.db")
        backup_path = tmp_path / "backup.db"
        destination = tmp_path / "destination.db"
        await repository.backup_to(backup_path)
        destination.write_bytes(b"keep me")

        with pytest.raises(FileExistsError, match="already exists"):
            await repository.restore_backup_to(backup_path, destination)
        assert destination.read_bytes() == b"keep me"

    async def test_restore_backup_to_rejects_invalid_source_without_destination(
        self, tmp_path: Path
    ) -> None:
        source = tmp_path / "invalid.db"
        destination = tmp_path / "restored.db"
        source.write_bytes(b"not sqlite")
        repository = SQLiteRepository(db_path=tmp_path / "source.db")

        with pytest.raises(sqlite3.DatabaseError):
            await repository.restore_backup_to(source, destination)
        assert not destination.exists()

    async def test_unsupported_schema_version_fails_closed(self, tmp_path: Path) -> None:
        db_path = tmp_path / "future.db"
        with sqlite3.connect(db_path) as conn:
            conn.execute("CREATE TABLE schema_meta (version INTEGER PRIMARY KEY)")
            conn.execute("INSERT INTO schema_meta (version) VALUES (99)")
        with pytest.raises(RuntimeError, match="unsupported database schema version"):
            SQLiteRepository(db_path=db_path)

    async def test_idempotent_schema_creation(self, tmp_path: Path) -> None:
        """Constructing twice does not raise."""
        path = tmp_path / "test.db"
        SQLiteRepository(db_path=path)
        # Second construction runs ensure_schema again (no-op).
        SQLiteRepository(db_path=path)

    async def test_lifecycle_methods_are_no_ops(self, tmp_path: Path) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "test.db")
        await repo.initialize()
        await repo.close()
        await repo.save_graph(StorageSamples.graph("g"))
        assert (await repo.load_graph("g")).id == "g"

    async def test_restore_snapshot_missing_graph_or_tag(self, tmp_path: Path) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "test.db")
        with pytest.raises(FileNotFoundError, match="graph 'missing' not found"):
            await repo.restore_snapshot("missing", "v1")
        await repo.save_graph(StorageSamples.graph("g"))
        with pytest.raises(FileNotFoundError, match="snapshot 'v1' not found"):
            await repo.restore_snapshot("g", "v1")

    async def test_restore_backup_to_rejects_same_path(self, tmp_path: Path) -> None:
        repository = SQLiteRepository(db_path=tmp_path / "source.db")
        backup_path = tmp_path / "backup.db"
        await repository.backup_to(backup_path)
        with pytest.raises(ValueError, match="differ from the source backup"):
            await repository.restore_backup_to(backup_path, backup_path)

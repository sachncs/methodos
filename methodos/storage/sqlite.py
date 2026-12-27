"""SQLite graph store: the production default for single-host deployments.

`SQLiteRepository` keeps graphs, snapshots, trajectories, evolution events and
shared rate-limit windows in one SQLite file opened through
`methodos.storage.backends.SqliteDatabase` (WAL, busy timeout, foreign keys).
Every public coroutine runs its blocking SQLite work in a worker thread through
a synchronous `*_sync` method, and read-modify-write operations hold an
`IMMEDIATE` transaction so independent processes serialize correctly.
"""

from __future__ import annotations

import asyncio
import math
import os
import sqlite3
import tempfile
import time
from collections.abc import AsyncIterator
from contextlib import AbstractContextManager, closing
from pathlib import Path
from typing import ClassVar

import structlog

from methodos.domain.schema import ProceduralGraph
from methodos.migrations import Migration, MigrationRunner
from methodos.storage.backends import SqliteDatabase
from methodos.storage.contracts import (
    CorruptRecordError,
    EvolutionEvent,
    GraphAlreadyExistsError,
    GraphRevisionConflictError,
    StorageComponent,
    Trajectory,
)
from methodos.storage.tracing import StorageTracer
from methodos.storage.vector import SilentVectorIndex, VectorIndex

__all__ = [
    "SQLITE_MIGRATIONS",
    "SQLITE_REQUIRED_TABLES",
    "SQLITE_SCHEMA",
    "SQLITE_SCHEMA_VERSION",
    "SQLiteRepository",
]

logger = structlog.get_logger(__name__)

SQLITE_MIGRATIONS = MigrationRunner((Migration(version=1, statements=()),))
SQLITE_SCHEMA_VERSION: int = SQLITE_MIGRATIONS.latest_version

SQLITE_SCHEMA: str = """
CREATE TABLE IF NOT EXISTS schema_meta (
    version INTEGER PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS graphs (
    id TEXT PRIMARY KEY,
    schema_version INTEGER NOT NULL,
    body TEXT NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS trajectories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    graph_id TEXT NOT NULL,
    split TEXT NOT NULL,
    score REAL NOT NULL,
    body TEXT NOT NULL,
    ts REAL NOT NULL,
    FOREIGN KEY (graph_id) REFERENCES graphs(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_trajectories_graph_split
    ON trajectories(graph_id, split, ts);

CREATE TABLE IF NOT EXISTS snapshots (
    graph_id TEXT NOT NULL,
    tag TEXT NOT NULL,
    body TEXT NOT NULL,
    ts REAL NOT NULL,
    PRIMARY KEY (graph_id, tag),
    FOREIGN KEY (graph_id) REFERENCES graphs(id)
);

CREATE TABLE IF NOT EXISTS rejection_memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    graph_id TEXT NOT NULL,
    body TEXT NOT NULL,
    val_score REAL NOT NULL,
    ts REAL NOT NULL,
    FOREIGN KEY (graph_id) REFERENCES graphs(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_rejection_graph_ts
    ON rejection_memory(graph_id, ts);

CREATE TABLE IF NOT EXISTS evolution_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    graph_id TEXT NOT NULL,
    round_index INTEGER NOT NULL,
    outcome TEXT NOT NULL,
    current_score REAL NOT NULL,
    candidate_score REAL,
    edit_count INTEGER NOT NULL,
    created_at REAL NOT NULL,
    FOREIGN KEY (graph_id) REFERENCES graphs(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_evolution_events_graph_round
    ON evolution_events(graph_id, round_index, created_at);

CREATE TABLE IF NOT EXISTS rate_limits (
    key TEXT PRIMARY KEY,
    window_started REAL NOT NULL,
    request_count INTEGER NOT NULL
);
"""

SQLITE_REQUIRED_TABLES = frozenset(
    {
        "schema_meta",
        "graphs",
        "trajectories",
        "snapshots",
        "rejection_memory",
        "evolution_events",
        "rate_limits",
    }
)


class SQLiteRepository:
    """`Repository`, `RateLimiter` and `BackupStore` backed by one SQLite file.

    Attributes:
        db_path: SQLite file path (shareable with `SqliteVecIndex`).
        vector_index: Semantic index for graph nodes.
        database: Connection factory and schema helper for `db_path`.
        RATE_LIMIT_WINDOW_SECONDS: Length of one rate-limit window.
        tracer: Opens a span around every graph and backup operation.
    """

    RATE_LIMIT_WINDOW_SECONDS: ClassVar[float] = 60.0
    tracer: ClassVar[StorageTracer] = StorageTracer("sqlite")

    def __init__(
        self,
        *,
        db_path: Path,
        vector_index: VectorIndex | None = None,
    ) -> None:
        """Open or create the database and apply the schema.

        Args:
            db_path: SQLite file path (shared with `SqliteVecIndex`).
            vector_index: Optional vector index; defaults to a silent no-op
                index. Set to a `SqliteVecIndex` to enable semantic recall.

        Raises:
            MigrationError: If the stored schema version is unsupported.
        """
        self.db_path = Path(db_path)
        self.vector_index: VectorIndex = vector_index or SilentVectorIndex()
        self.database = SqliteDatabase(
            self.db_path, pragmas=("foreign_keys = ON", "synchronous = NORMAL")
        )
        self.ensure_schema()

    def ensure_schema(self) -> None:
        """Create tables and indices if needed, then run pending migrations."""
        self.database.apply_schema(
            SqliteDatabase.statements(SQLITE_SCHEMA), migrations=SQLITE_MIGRATIONS
        )

    def connect(self) -> AbstractContextManager[sqlite3.Connection]:
        """Open a configured connection that is closed when its block exits.

        Returns:
            A context manager yielding the connection.
        """
        return self.database.connect()

    async def initialize(self) -> None:
        """Do nothing: the schema is applied on construction."""

    async def close(self) -> None:
        """Do nothing: every operation uses a short-lived connection."""

    async def consume_rate_limit(self, key: str, limit: int) -> tuple[bool, int]:
        """Atomically consume a request in a shared one-minute SQLite window.

        Args:
            key: Rate-limit bucket.
            limit: Requests allowed per window.

        Returns:
            `(allowed, retry_after_seconds)`.

        Raises:
            ValueError: If `key` is empty or `limit` is not positive.
        """
        if not key:
            raise ValueError("key must not be empty")
        if limit < 1:
            raise ValueError("limit must be positive")
        return await asyncio.to_thread(self.consume_rate_limit_sync, key, limit)

    def consume_rate_limit_sync(self, key: str, limit: int) -> tuple[bool, int]:
        """Count one request inside an immediate transaction.

        Creating a bucket for a new key also deletes every bucket whose window
        has ended, so the table stays bounded by the keys seen in the last
        minute.

        Args:
            key: Rate-limit bucket.
            limit: Requests allowed per window.

        Returns:
            `(allowed, retry_after_seconds)`.
        """
        now = time.time()
        with self.database.transaction() as conn:
            row = conn.execute(
                "SELECT window_started, request_count FROM rate_limits WHERE key = ?",
                (key,),
            ).fetchone()
            if row is None:
                window_started = now
                request_count = 1
                expired = conn.execute(
                    "DELETE FROM rate_limits WHERE window_started <= ?",
                    (now - self.RATE_LIMIT_WINDOW_SECONDS,),
                ).rowcount
                conn.execute(
                    "INSERT INTO rate_limits (key, window_started, request_count) VALUES (?, ?, ?)",
                    (key, window_started, request_count),
                )
                if expired:
                    logger.debug("rate_limit_buckets_expired", backend="sqlite", count=expired)
            elif now - float(row["window_started"]) >= 60:
                window_started = now
                request_count = 1
                conn.execute(
                    "UPDATE rate_limits SET window_started = ?, request_count = ? WHERE key = ?",
                    (window_started, request_count, key),
                )
            else:
                window_started = float(row["window_started"])
                request_count = int(row["request_count"]) + 1
                conn.execute(
                    "UPDATE rate_limits SET request_count = ? WHERE key = ?",
                    (request_count, key),
                )
        retry_after = max(1, math.ceil(window_started + 60 - now))
        allowed = request_count <= limit
        logger.debug(
            "rate_limit_consumed",
            backend="sqlite",
            key=key,
            request_count=request_count,
            allowed=allowed,
        )
        return allowed, retry_after

    async def backup_to(self, destination: Path) -> None:
        """Create an atomic online backup and verify SQLite integrity.

        Args:
            destination: Path of the new backup file.

        Raises:
            ValueError: If `destination` is the source database.
        """
        with self.tracer.span("backup_to"):
            target = Path(destination)
            if target.resolve() == self.db_path.resolve():
                raise ValueError("backup destination must differ from the source database")
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary_path = tempfile.mkstemp(
                prefix=f"{target.name}.", suffix=".tmp", dir=str(target.parent)
            )
            os.close(fd)
            await asyncio.to_thread(self.backup_to_sync, Path(temporary_path), target)
            logger.info("sqlite_backup_created", path=str(target))

    def backup_to_sync(self, temporary: Path, target: Path) -> None:
        """Copy the database into `temporary`, check it and publish it as `target`.

        Args:
            temporary: Scratch file next to `target`; removed on failure.
            target: Final backup path.

        Raises:
            RuntimeError: If the copy fails its integrity check.
        """
        try:
            with self.connect() as source, closing(sqlite3.connect(temporary)) as backup:
                source.backup(backup)
                integrity = backup.execute("PRAGMA integrity_check").fetchone()[0]
                if integrity != "ok":
                    raise RuntimeError(  # pragma: no cover - defensive SQLite failure
                        f"SQLite backup integrity check failed: {integrity}"
                    )
            os.replace(temporary, target)
        finally:
            if temporary.exists():
                temporary.unlink()

    async def verify_backup(self, database_path: Path) -> None:
        """Verify an existing backup before using it for recovery.

        Args:
            database_path: Path of the backup file.

        Raises:
            FileNotFoundError: If the backup does not exist.
            RuntimeError: If integrity, schema version or tables are wrong.
        """
        with self.tracer.span("verify_backup"):
            path = Path(database_path)
            if not path.is_file():
                raise FileNotFoundError(f"backup database not found: {path}")
            await asyncio.to_thread(self.verify_backup_sync, path)
            logger.info("sqlite_backup_verified", path=str(path))

    @staticmethod
    def verify_backup_sync(path: Path) -> None:
        """Check a database file's integrity, schema version and tables.

        Args:
            path: Database file to check.

        Raises:
            RuntimeError: If integrity, schema version or tables are wrong.
        """
        with closing(sqlite3.connect(path)) as database:
            integrity = database.execute("PRAGMA integrity_check").fetchone()[0]
            if integrity != "ok":
                raise RuntimeError(f"SQLite backup integrity check failed: {integrity}")
            row = database.execute("SELECT version FROM schema_meta LIMIT 1").fetchone()
            if row is None or row[0] != SQLITE_SCHEMA_VERSION:
                version = None if row is None else row[0]
                raise RuntimeError(
                    f"unsupported backup schema version {version}; expected {SQLITE_SCHEMA_VERSION}"
                )
            tables = {
                table_row[0]
                for table_row in database.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            missing = sorted(SQLITE_REQUIRED_TABLES - tables)
            if missing:
                raise RuntimeError(
                    "SQLite backup is missing required tables: " + ", ".join(missing)
                )

    async def restore_backup_to(self, source: Path, destination: Path) -> None:
        """Restore a verified backup to a new path without overwriting files.

        The destination is created atomically only after the source and the
        temporary restored database pass the same integrity and schema checks.
        Existing destinations are rejected so recovery cannot silently destroy
        an active or previously recovered database.

        Args:
            source: Path of the verified backup.
            destination: Path of the database to create.

        Raises:
            ValueError: If `source` and `destination` are the same file.
            FileExistsError: If `destination` already exists.
        """
        with self.tracer.span("restore_backup_to"):
            source_path = Path(source)
            target = Path(destination)
            if source_path.resolve() == target.resolve():
                raise ValueError("restore destination must differ from the source backup")
            if target.exists():
                raise FileExistsError(f"restore destination already exists: {target}")

            await self.verify_backup(source_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary_path = tempfile.mkstemp(
                prefix=f"{target.name}.", suffix=".tmp", dir=str(target.parent)
            )
            os.close(fd)
            try:
                await asyncio.to_thread(
                    self.restore_backup_sync, source_path, Path(temporary_path), target
                )
            except FileExistsError as exc:
                raise FileExistsError(f"restore destination already exists: {target}") from exc
            await self.verify_backup(target)
            logger.info("sqlite_backup_restored", source=str(source_path), path=str(target))

    @staticmethod
    def restore_backup_sync(source: Path, temporary: Path, target: Path) -> None:
        """Copy `source` into `temporary`, check it and hard-link it as `target`.

        Hard-linking the completed temporary file makes publication atomic and
        fails safely if another process won the race.

        Args:
            source: Verified backup file.
            temporary: Scratch file next to `target`; always removed.
            target: Database path to create.

        Raises:
            FileExistsError: If `target` appeared concurrently.
            RuntimeError: If the copy fails its integrity check.
        """
        try:
            with (
                closing(sqlite3.connect(source)) as backup,
                closing(sqlite3.connect(temporary)) as restored,
            ):
                backup.backup(restored)
                integrity = restored.execute("PRAGMA integrity_check").fetchone()[0]
                if integrity != "ok":  # pragma: no cover - defensive SQLite failure
                    raise RuntimeError(
                        f"restored SQLite database integrity check failed: {integrity}"
                    )
            os.link(temporary, target)
        finally:
            if temporary.exists():
                temporary.unlink()

    async def load_graph(self, graph_id: str) -> ProceduralGraph:
        """Load and return the graph identified by `graph_id`.

        Args:
            graph_id: Identifier of the graph.

        Returns:
            The stored graph.

        Raises:
            FileNotFoundError: If `graph_id` has no row in `graphs`.
            CorruptRecordError: If the stored body is not a valid graph.
        """
        with self.tracer.span("load_graph", graph_id=graph_id):
            return await asyncio.to_thread(self.load_graph_sync, graph_id)

    def load_graph_sync(self, graph_id: str) -> ProceduralGraph:
        """Read and validate one graph row.

        Args:
            graph_id: Identifier of the graph.

        Returns:
            The stored graph.

        Raises:
            FileNotFoundError: If `graph_id` has no row in `graphs`.
            CorruptRecordError: If the stored body is not a valid graph.
        """
        with self.connect() as conn:
            row = conn.execute("SELECT body FROM graphs WHERE id = ?", (graph_id,)).fetchone()
        if row is None:
            raise FileNotFoundError(f"graph {graph_id!r} not found")
        try:
            return ProceduralGraph.model_validate_json(row["body"])
        except ValueError as exc:
            raise CorruptRecordError(f"corrupt SQLite graph record {graph_id!r}") from exc

    async def save_graph(self, graph: ProceduralGraph) -> None:
        """Upsert `graph`; uses UPDATE-then-INSERT so snapshot rows survive.

        Args:
            graph: Graph to store; its `revision` is updated in place.
        """
        with self.tracer.span("save_graph", graph_id=graph.id):
            await asyncio.to_thread(self.save_graph_sync, graph)
            logger.info("graph_saved", backend="sqlite", graph_id=graph.id, revision=graph.revision)

    def save_graph_sync(self, graph: ProceduralGraph) -> None:
        """Insert or update one graph inside an immediate transaction.

        Args:
            graph: Graph to store; its `revision` is updated in place.
        """
        ts = time.time()
        with self.database.transaction() as conn:
            existing = conn.execute("SELECT body FROM graphs WHERE id = ?", (graph.id,)).fetchone()
            if existing is None:
                body = graph.model_dump_json()
                conn.execute(
                    "INSERT INTO graphs (id, schema_version, body, updated_at) VALUES (?, ?, ?, ?)",
                    (graph.id, graph.schema_version, body, ts),
                )
            else:
                current = ProceduralGraph.model_validate_json(existing[0])
                graph.revision = current.revision + 1
                body = graph.model_dump_json()
                conn.execute(
                    "UPDATE graphs SET schema_version = ?, body = ?, updated_at = ? WHERE id = ?",
                    (graph.schema_version, body, ts, graph.id),
                )

    async def save_graph_if_revision(
        self, graph: ProceduralGraph, expected_revision: int
    ) -> ProceduralGraph:
        """Compare and swap a graph in one SQLite write transaction.

        Args:
            graph: Replacement graph.
            expected_revision: Revision the caller last read.

        Returns:
            The saved graph with its new revision.

        Raises:
            FileNotFoundError: If the graph does not exist.
            GraphRevisionConflictError: If the stored revision differs.
        """
        with self.tracer.span("save_graph_if_revision", graph_id=graph.id):
            updated = await asyncio.to_thread(
                self.save_graph_if_revision_sync, graph, expected_revision
            )
            logger.info(
                "graph_saved", backend="sqlite", graph_id=updated.id, revision=updated.revision
            )
            return updated

    def save_graph_if_revision_sync(
        self, graph: ProceduralGraph, expected_revision: int
    ) -> ProceduralGraph:
        """Check the stored revision and update the graph atomically.

        Args:
            graph: Replacement graph.
            expected_revision: Revision the caller last read.

        Returns:
            The saved graph with its new revision.

        Raises:
            FileNotFoundError: If the graph does not exist.
            GraphRevisionConflictError: If the stored revision differs.
        """
        with self.database.transaction() as conn:
            row = conn.execute("SELECT body FROM graphs WHERE id = ?", (graph.id,)).fetchone()
            if row is None:
                raise FileNotFoundError(f"graph {graph.id!r} not found")
            current = ProceduralGraph.model_validate_json(row[0])
            if current.revision != expected_revision:
                raise GraphRevisionConflictError.detected(
                    backend="sqlite",
                    graph_id=graph.id,
                    expected_revision=expected_revision,
                    current_revision=current.revision,
                )
            updated = graph.model_copy(update={"revision": current.revision + 1})
            conn.execute(
                "UPDATE graphs SET schema_version = ?, body = ?, updated_at = ? WHERE id = ?",
                (
                    updated.schema_version,
                    updated.model_dump_json(),
                    time.time(),
                    graph.id,
                ),
            )
            return updated

    async def create_graph(self, graph: ProceduralGraph) -> None:
        """Create a graph atomically without replacing an existing graph.

        Args:
            graph: Graph to create.

        Raises:
            GraphAlreadyExistsError: If the id is taken.
        """
        with self.tracer.span("create_graph", graph_id=graph.id):
            await asyncio.to_thread(self.create_graph_sync, graph)
            logger.info(
                "graph_created", backend="sqlite", graph_id=graph.id, revision=graph.revision
            )

    def create_graph_sync(self, graph: ProceduralGraph) -> None:
        """Insert one graph row inside an immediate transaction.

        Args:
            graph: Graph to create.

        Raises:
            GraphAlreadyExistsError: If the id is taken.
        """
        body = graph.model_dump_json()
        ts = time.time()
        try:
            with self.database.transaction() as conn:
                conn.execute(
                    "INSERT INTO graphs (id, schema_version, body, updated_at) VALUES (?, ?, ?, ?)",
                    (graph.id, graph.schema_version, body, ts),
                )
        except sqlite3.IntegrityError as exc:
            raise GraphAlreadyExistsError(f"graph {graph.id!r} already exists") from exc

    async def snapshot(self, graph_id: str, tag: str) -> None:
        """Persist a tagged snapshot of `graph_id`'s current state.

        Args:
            graph_id: Identifier of the graph.
            tag: Snapshot name.
        """
        await self.write_snapshot(graph_id, tag, expected_revision=None)

    async def snapshot_if_revision(
        self,
        graph_id: str,
        tag: str,
        *,
        expected_revision: int,
    ) -> None:
        """Persist a snapshot only when the current revision matches.

        Args:
            graph_id: Identifier of the graph.
            tag: Snapshot name.
            expected_revision: Revision the caller last read.
        """
        await self.write_snapshot(graph_id, tag, expected_revision=expected_revision)

    async def write_snapshot(
        self,
        graph_id: str,
        tag: str,
        *,
        expected_revision: int | None,
    ) -> None:
        """Persist a snapshot inside one SQLite write transaction.

        Args:
            graph_id: Identifier of the graph.
            tag: Snapshot name; validated by `StorageComponent`.
            expected_revision: Required current revision, or `None` for any.

        Raises:
            ValueError: If `tag` is not a safe storage name.
            FileNotFoundError: If the graph does not exist.
            GraphRevisionConflictError: If the current revision differs.
        """
        with self.tracer.span("write_snapshot", graph_id=graph_id):
            StorageComponent.validate(tag, field="tag")
            await asyncio.to_thread(self.write_snapshot_sync, graph_id, tag, expected_revision)
            logger.info("graph_snapshotted", backend="sqlite", graph_id=graph_id, tag=tag)

    def write_snapshot_sync(self, graph_id: str, tag: str, expected_revision: int | None) -> None:
        """Copy the current graph body into `snapshots` atomically.

        Args:
            graph_id: Identifier of the graph.
            tag: Validated snapshot name.
            expected_revision: Required current revision, or `None` for any.

        Raises:
            FileNotFoundError: If the graph does not exist.
            GraphRevisionConflictError: If the current revision differs.
        """
        with self.database.transaction() as conn:
            row = conn.execute("SELECT body FROM graphs WHERE id = ?", (graph_id,)).fetchone()
            if row is None:
                raise FileNotFoundError(f"graph {graph_id!r} not found")
            body = row["body"]
            if expected_revision is not None:
                current = ProceduralGraph.model_validate_json(body)
                if current.revision != expected_revision:
                    raise GraphRevisionConflictError.detected(
                        backend="sqlite",
                        graph_id=graph_id,
                        expected_revision=expected_revision,
                        current_revision=current.revision,
                    )
            conn.execute(
                "INSERT OR REPLACE INTO snapshots (graph_id, tag, body, ts) VALUES (?, ?, ?, ?)",
                (graph_id, tag, body, time.time()),
            )

    async def restore_snapshot(
        self,
        graph_id: str,
        tag: str,
        *,
        expected_revision: int | None = None,
    ) -> ProceduralGraph:
        """Restore a tagged snapshot in one SQLite write transaction.

        Args:
            graph_id: Identifier of the graph.
            tag: Snapshot name; validated by `StorageComponent`.
            expected_revision: Revision the caller last read, if guarded.

        Returns:
            The restored graph with its new revision.

        Raises:
            ValueError: If `tag` is not a safe storage name.
            FileNotFoundError: If the graph or snapshot does not exist.
            GraphRevisionConflictError: If the current revision differs.
        """
        with self.tracer.span("restore_snapshot", graph_id=graph_id):
            StorageComponent.validate(tag, field="tag")
            restored = await asyncio.to_thread(
                self.restore_snapshot_sync, graph_id, tag, expected_revision
            )
            logger.info(
                "graph_restored",
                backend="sqlite",
                graph_id=graph_id,
                tag=tag,
                revision=restored.revision,
            )
            return restored

    def restore_snapshot_sync(
        self, graph_id: str, tag: str, expected_revision: int | None
    ) -> ProceduralGraph:
        """Replace the graph body with a snapshot as a new revision.

        Args:
            graph_id: Identifier of the graph.
            tag: Validated snapshot name.
            expected_revision: Revision the caller last read, if guarded.

        Returns:
            The restored graph with its new revision.

        Raises:
            FileNotFoundError: If the graph or snapshot does not exist.
            GraphRevisionConflictError: If the current revision differs.
        """
        with self.database.transaction() as conn:
            current_row = conn.execute(
                "SELECT body FROM graphs WHERE id = ?", (graph_id,)
            ).fetchone()
            if current_row is None:
                raise FileNotFoundError(f"graph {graph_id!r} not found")
            current_revision = ProceduralGraph.model_validate_json(current_row[0]).revision
            if expected_revision is not None and current_revision != expected_revision:
                raise GraphRevisionConflictError.detected(
                    backend="sqlite",
                    graph_id=graph_id,
                    expected_revision=expected_revision,
                    current_revision=current_revision,
                )
            snapshot_row = conn.execute(
                "SELECT body FROM snapshots WHERE graph_id = ? AND tag = ?",
                (graph_id, tag),
            ).fetchone()
            if snapshot_row is None:
                raise FileNotFoundError(f"snapshot {tag!r} not found for graph {graph_id!r}")
            snapshot = ProceduralGraph.model_validate_json(snapshot_row[0])
            restored = snapshot.model_copy(
                update={"id": graph_id, "revision": current_revision + 1}
            )
            conn.execute(
                "UPDATE graphs SET schema_version = ?, body = ?, updated_at = ? WHERE id = ?",
                (
                    restored.schema_version,
                    restored.model_dump_json(),
                    time.time(),
                    graph_id,
                ),
            )
            return restored

    async def append_trajectory(self, graph_id: str, split: str, trajectory: Trajectory) -> None:
        """Append `trajectory` to `graph_id`'s `split` log.

        Args:
            graph_id: Identifier of the graph; must exist (foreign key).
            split: Trajectory split.
            trajectory: Trajectory to append.
        """
        with self.tracer.span("append_trajectory", graph_id=graph_id):
            await asyncio.to_thread(self.append_trajectory_sync, graph_id, split, trajectory)
            logger.debug("trajectory_appended", backend="sqlite", graph_id=graph_id, split=split)

    def append_trajectory_sync(self, graph_id: str, split: str, trajectory: Trajectory) -> None:
        """Insert one trajectory row.

        Args:
            graph_id: Identifier of the graph.
            split: Trajectory split.
            trajectory: Trajectory to append.
        """
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO trajectories (graph_id, split, score, body, ts) VALUES (?, ?, ?, ?, ?)",
                (graph_id, split, trajectory.score, trajectory.to_json(), time.time()),
            )

    async def read_trajectories(self, graph_id: str, split: str) -> AsyncIterator[Trajectory]:
        """Yield trajectories for `graph_id` from `split`, oldest first.

        Args:
            graph_id: Identifier of the graph.
            split: Trajectory split.

        Yields:
            Each stored trajectory.
        """
        bodies = await asyncio.to_thread(self.read_trajectory_bodies_sync, graph_id, split)
        for body in bodies:
            yield Trajectory.from_json(body)

    def read_trajectory_bodies_sync(self, graph_id: str, split: str) -> list[str]:
        """Read the JSON bodies of a split's trajectories, oldest first.

        Args:
            graph_id: Identifier of the graph.
            split: Trajectory split.

        Returns:
            The stored bodies in timestamp order.
        """
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT body FROM trajectories WHERE graph_id = ? AND split = ? ORDER BY ts ASC",
                (graph_id, split),
            ).fetchall()
        return [str(row["body"]) for row in rows]

    async def append_evolution_event(self, event: EvolutionEvent) -> None:
        """Append an immutable evolution decision.

        Args:
            event: Decision to record; its graph must exist (foreign key).
        """
        with self.tracer.span("append_evolution_event", graph_id=event.graph_id):
            await asyncio.to_thread(self.append_evolution_event_sync, event)
            logger.debug(
                "evolution_event_appended",
                backend="sqlite",
                graph_id=event.graph_id,
                round_index=event.round_index,
                outcome=event.outcome,
            )

    def append_evolution_event_sync(self, event: EvolutionEvent) -> None:
        """Insert one evolution-event row.

        Args:
            event: Decision to record.
        """
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO evolution_events "
                "(graph_id, round_index, outcome, current_score, candidate_score, "
                "edit_count, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    event.graph_id,
                    event.round_index,
                    event.outcome,
                    event.current_score,
                    event.candidate_score,
                    event.edit_count,
                    event.created_at,
                ),
            )

    async def read_evolution_events(self, graph_id: str) -> AsyncIterator[EvolutionEvent]:
        """Yield evolution decisions for `graph_id`, oldest first.

        Args:
            graph_id: Identifier of the graph.

        Yields:
            Each recorded decision.
        """
        for event in await asyncio.to_thread(self.read_evolution_events_sync, graph_id):
            yield event

    def read_evolution_events_sync(self, graph_id: str) -> list[EvolutionEvent]:
        """Read a graph's evolution events in insertion order.

        Args:
            graph_id: Identifier of the graph.

        Returns:
            The recorded decisions, oldest first.
        """
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT round_index, outcome, current_score, candidate_score, "
                "edit_count, created_at FROM evolution_events "
                "WHERE graph_id = ? ORDER BY id ASC",
                (graph_id,),
            ).fetchall()
        return [EvolutionEvent(graph_id=graph_id, **dict(row)) for row in rows]

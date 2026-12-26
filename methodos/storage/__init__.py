"""Persistence layer for `methodos`.

This module provides:
- `Repository` Protocol: async interface for graph + trajectory storage.
- `VectorIndex` Protocol: sync interface for semantic search.
- `ScoredMatch`, `Task`, `Trajectory`: data classes used by both this
  module and `methodos.evolution`.
- `SilentVectorIndex`: default VectorIndex; satisfies the Protocol with no
  side effects. Production deployments opt into `SqliteVecIndex`.
- `FilesystemRepository`: JSON-based persistence for development.
- `SQLiteRepository`: production default with WAL + FK + indices.
- `PostgresRepository`: optional pooled backend for horizontally scaled service deployments.
- `SqliteVecIndex`: sqlite-vec integration for semantic search.
- `build_repository()`: env-driven factory selecting backend.

Engineering notes:
- Public repository configuration is documented; implementation-only state
  follows the one-leading-underscore convention.
- No lazy imports; `sqlite3`, `aiosqlite`, `aiofiles`, `sqlite_vec` are
  all top-level.
- SQLite schema is idempotent and uses FK + WAL for safety.
- `Task` and `Trajectory` live here (not in `evolution`) because they
  are persistence shapes; `evolution` imports them.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from methodos.domain.schema import ProceduralGraph
from methodos.migrations import Migration, MigrationRunner
from methodos.storage.contracts import (
    BackupStore,
    CorruptRecordError,
    EvolutionEvent,
    GraphAlreadyExistsError,
    GraphRevisionConflictError,
    RateLimiter,
    Repository,
    ScoredMatch,
    StorageComponent,
    Task,
    Trajectory,
)
from methodos.storage.filesystem import FilesystemRepository
from methodos.storage.sqlite import SQLiteRepository
from methodos.storage.vector import SilentVectorIndex, SqliteVecIndex, VectorIndex

logger = logging.getLogger(__name__)


SCHEMA_MIGRATIONS = MigrationRunner((Migration(version=1, statements=()),))


# ----------------------------------------------------------------------------
# PostgresRepository (opt-in via PGRAPH_BACKEND=postgres)
# ----------------------------------------------------------------------------


POSTGRES_SCHEMA: str = """
CREATE TABLE IF NOT EXISTS methodos_schema_meta (version INTEGER PRIMARY KEY);
CREATE TABLE IF NOT EXISTS methodos_graphs (
    id TEXT PRIMARY KEY,
    schema_version INTEGER NOT NULL,
    revision BIGINT NOT NULL DEFAULT 0,
    body TEXT NOT NULL,
    updated_at DOUBLE PRECISION NOT NULL
);
CREATE TABLE IF NOT EXISTS methodos_trajectories (
    id BIGSERIAL PRIMARY KEY,
    graph_id TEXT NOT NULL REFERENCES methodos_graphs(id) ON DELETE CASCADE,
    split TEXT NOT NULL,
    score DOUBLE PRECISION NOT NULL,
    body TEXT NOT NULL,
    ts DOUBLE PRECISION NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_methodos_trajectories_graph_split
    ON methodos_trajectories(graph_id, split, ts);
CREATE TABLE IF NOT EXISTS methodos_snapshots (
    graph_id TEXT NOT NULL REFERENCES methodos_graphs(id) ON DELETE CASCADE,
    tag TEXT NOT NULL,
    body TEXT NOT NULL,
    ts DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (graph_id, tag)
);
CREATE TABLE IF NOT EXISTS methodos_evolution_events (
    id BIGSERIAL PRIMARY KEY,
    graph_id TEXT NOT NULL REFERENCES methodos_graphs(id) ON DELETE CASCADE,
    round_index INTEGER NOT NULL,
    outcome TEXT NOT NULL,
    current_score DOUBLE PRECISION NOT NULL,
    candidate_score DOUBLE PRECISION,
    edit_count INTEGER NOT NULL,
    created_at DOUBLE PRECISION NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_methodos_evolution_events_graph_round
    ON methodos_evolution_events(graph_id, round_index, created_at);
CREATE TABLE IF NOT EXISTS methodos_rate_limits (
    key TEXT PRIMARY KEY,
    window_started DOUBLE PRECISION NOT NULL,
    request_count INTEGER NOT NULL
);
"""


def _load_asyncpg() -> Any:
    """Load the optional Postgres driver only when that backend is selected."""
    try:
        import asyncpg
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise RuntimeError(
            "asyncpg is not installed; install methodos[postgres] to enable Postgres"
        ) from exc
    return asyncpg


class PostgresRepository:
    """Pooled Postgres Repository for horizontally scaled deployments."""

    def __init__(self, *, dsn: str, min_size: int = 1, max_size: int = 10) -> None:
        """Configure a pooled repository without opening network connections."""
        if not dsn.strip():
            raise ValueError("dsn must not be empty")
        if min_size < 1 or max_size < min_size:
            raise ValueError("pool sizes must satisfy 1 <= min_size <= max_size")
        self.dsn = dsn
        self.min_size = min_size
        self.max_size = max_size
        self._pool: Any | None = None

    async def initialize(self) -> None:
        """Open the pool and create/validate the current schema."""
        if self._pool is not None:
            return
        asyncpg = _load_asyncpg()
        self._pool = await asyncpg.create_pool(
            dsn=self.dsn, min_size=self.min_size, max_size=self.max_size
        )
        try:
            async with self._pool.acquire() as conn:
                await conn.execute(POSTGRES_SCHEMA)
                version = await conn.fetchval("SELECT version FROM methodos_schema_meta LIMIT 1")
                await SCHEMA_MIGRATIONS.apply_asyncpg(
                    conn,
                    0 if version is None else int(version),
                    metadata_table="methodos_schema_meta",
                )
        except Exception:
            await self.close()
            raise

    async def close(self) -> None:
        """Close the connection pool if it is open."""
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def consume_rate_limit(self, key: str, limit: int) -> tuple[bool, int]:
        """Atomically consume a request in a shared one-minute window."""
        if not key:
            raise ValueError("key must not be empty")
        if limit < 1:
            raise ValueError("limit must be positive")
        pool = await self._get_pool()
        now = time.time()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """INSERT INTO methodos_rate_limits (key, window_started, request_count)
                VALUES ($1, $2, 1)
                ON CONFLICT (key) DO UPDATE SET
                    window_started = CASE WHEN $2 - methodos_rate_limits.window_started >= 60
                        THEN $2 ELSE methodos_rate_limits.window_started END,
                    request_count = CASE WHEN $2 - methodos_rate_limits.window_started >= 60
                        THEN 1 ELSE methodos_rate_limits.request_count + 1 END
                RETURNING window_started, request_count""",
                key,
                now,
            )
        window_started = float(row["window_started"])
        request_count = int(row["request_count"])
        retry_after = max(1, math.ceil(window_started + 60 - now))
        return request_count <= limit, retry_after

    async def _get_pool(self) -> Any:
        await self.initialize()
        assert self._pool is not None
        return self._pool

    async def load_graph(self, graph_id: str) -> ProceduralGraph:
        """Load a graph by public id."""
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            body = await conn.fetchval("SELECT body FROM methodos_graphs WHERE id = $1", graph_id)
        if body is None:
            raise FileNotFoundError(f"graph {graph_id!r} not found")
        return ProceduralGraph.model_validate_json(body)

    async def save_graph(self, graph: ProceduralGraph) -> None:
        """Upsert a graph and increment its revision atomically."""
        pool = await self._get_pool()
        async with pool.acquire() as conn, conn.transaction():
            current = await conn.fetchrow(
                "SELECT revision FROM methodos_graphs WHERE id = $1 FOR UPDATE", graph.id
            )
            graph.revision = 0 if current is None else int(current["revision"]) + 1
            await conn.execute(
                """INSERT INTO methodos_graphs (id, schema_version, revision, body, updated_at)
                    VALUES ($1, $2, $3, $4, $5)
                    ON CONFLICT (id) DO UPDATE SET schema_version = EXCLUDED.schema_version,
                    revision = EXCLUDED.revision, body = EXCLUDED.body, updated_at = EXCLUDED.updated_at""",
                graph.id,
                graph.schema_version,
                graph.revision,
                graph.model_dump_json(),
                time.time(),
            )

    async def save_graph_if_revision(
        self, graph: ProceduralGraph, expected_revision: int
    ) -> ProceduralGraph:
        """Compare and swap a graph in one Postgres transaction."""
        pool = await self._get_pool()
        async with pool.acquire() as conn, conn.transaction():
            current = await conn.fetchrow(
                "SELECT revision FROM methodos_graphs WHERE id = $1 FOR UPDATE", graph.id
            )
            if current is None:
                raise FileNotFoundError(f"graph {graph.id!r} not found")
            revision = int(current["revision"])
            if revision != expected_revision:
                raise GraphRevisionConflictError(
                    f"graph {graph.id!r} revision changed from {expected_revision} to {revision}"
                )
            updated = graph.model_copy(update={"revision": revision + 1})
            await conn.execute(
                "UPDATE methodos_graphs SET schema_version = $1, revision = $2, body = $3, updated_at = $4 WHERE id = $5",
                updated.schema_version,
                updated.revision,
                updated.model_dump_json(),
                time.time(),
                graph.id,
            )
            return updated

    async def create_graph(self, graph: ProceduralGraph) -> None:
        """Create a graph atomically without replacing an existing graph."""
        pool = await self._get_pool()
        try:
            async with pool.acquire() as conn:
                await conn.execute(
                    "INSERT INTO methodos_graphs (id, schema_version, revision, body, updated_at) VALUES ($1, $2, $3, $4, $5)",
                    graph.id,
                    graph.schema_version,
                    graph.revision,
                    graph.model_dump_json(),
                    time.time(),
                )
        except Exception as exc:
            if exc.__class__.__name__ == "UniqueViolationError":
                raise GraphAlreadyExistsError(f"graph {graph.id!r} already exists") from exc
            raise

    async def snapshot(self, graph_id: str, tag: str) -> None:
        """Persist a tagged snapshot of the current graph."""
        await self._snapshot_with_revision(graph_id, tag, expected_revision=None)

    async def snapshot_if_revision(
        self,
        graph_id: str,
        tag: str,
        *,
        expected_revision: int,
    ) -> None:
        """Persist a snapshot only when the current revision matches."""
        await self._snapshot_with_revision(graph_id, tag, expected_revision=expected_revision)

    async def _snapshot_with_revision(
        self,
        graph_id: str,
        tag: str,
        *,
        expected_revision: int | None,
    ) -> None:
        """Persist a snapshot in one Postgres transaction."""
        StorageComponent.validate(tag, field="tag")
        pool = await self._get_pool()
        async with pool.acquire() as conn, conn.transaction():
            row = await conn.fetchrow(
                "SELECT body, revision FROM methodos_graphs WHERE id = $1 FOR UPDATE", graph_id
            )
            if row is None:
                raise FileNotFoundError(f"graph {graph_id!r} not found")
            revision = int(row["revision"])
            if expected_revision is not None and revision != expected_revision:
                raise GraphRevisionConflictError(
                    f"graph {graph_id!r} revision changed from {expected_revision} to {revision}"
                )
            await conn.execute(
                """INSERT INTO methodos_snapshots (graph_id, tag, body, ts) VALUES ($1, $2, $3, $4)
                    ON CONFLICT (graph_id, tag) DO UPDATE SET body = EXCLUDED.body, ts = EXCLUDED.ts""",
                graph_id,
                tag,
                row["body"],
                time.time(),
            )

    async def restore_snapshot(
        self,
        graph_id: str,
        tag: str,
        *,
        expected_revision: int | None = None,
    ) -> ProceduralGraph:
        """Restore a tagged snapshot in one Postgres transaction."""
        StorageComponent.validate(tag, field="tag")
        pool = await self._get_pool()
        async with pool.acquire() as conn, conn.transaction():
            current = await conn.fetchrow(
                "SELECT revision FROM methodos_graphs WHERE id = $1 FOR UPDATE", graph_id
            )
            if current is None:
                raise FileNotFoundError(f"graph {graph_id!r} not found")
            current_revision = int(current["revision"])
            if expected_revision is not None and current_revision != expected_revision:
                raise GraphRevisionConflictError(
                    f"graph {graph_id!r} revision changed from {expected_revision} "
                    f"to {current_revision}"
                )
            body = await conn.fetchval(
                "SELECT body FROM methodos_snapshots WHERE graph_id = $1 AND tag = $2",
                graph_id,
                tag,
            )
            if body is None:
                raise FileNotFoundError(f"snapshot {tag!r} not found for graph {graph_id!r}")
            restored = ProceduralGraph.model_validate_json(body).model_copy(
                update={"id": graph_id, "revision": current_revision + 1}
            )
            await conn.execute(
                "UPDATE methodos_graphs SET schema_version = $1, revision = $2, "
                "body = $3, updated_at = $4 WHERE id = $5",
                restored.schema_version,
                restored.revision,
                restored.model_dump_json(),
                time.time(),
                graph_id,
            )
            return restored

    async def append_trajectory(self, graph_id: str, split: str, trajectory: Trajectory) -> None:
        """Append a trajectory, enforcing the graph foreign key."""
        StorageComponent.validate(split, field="split")
        pool = await self._get_pool()
        body = json.dumps(
            {
                "task_query": trajectory.task.query,
                "score": trajectory.score,
                "steps": [list(s) for s in trajectory.steps],
            }
        )
        async with pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO methodos_trajectories (graph_id, split, score, body, ts) VALUES ($1, $2, $3, $4, $5)",
                graph_id,
                split,
                trajectory.score,
                body,
                time.time(),
            )

    async def append_evolution_event(self, event: EvolutionEvent) -> None:
        """Append an immutable evolution decision."""
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO methodos_evolution_events "
                "(graph_id, round_index, outcome, current_score, candidate_score, "
                "edit_count, created_at) VALUES ($1, $2, $3, $4, $5, $6, $7)",
                event.graph_id,
                event.round_index,
                event.outcome,
                event.current_score,
                event.candidate_score,
                event.edit_count,
                event.created_at,
            )

    def read_evolution_events(self, graph_id: str) -> AsyncIterator[EvolutionEvent]:
        """Return an async iterator over evolution decisions."""
        return self.read_evolution_events_impl(graph_id)

    async def read_evolution_events_impl(self, graph_id: str) -> AsyncIterator[EvolutionEvent]:
        """Yield evolution decisions oldest first."""
        pool = await self._get_pool()
        async with pool.acquire() as conn, conn.transaction():
            async for row in conn.cursor(
                "SELECT round_index, outcome, current_score, candidate_score, "
                "edit_count, created_at FROM methodos_evolution_events "
                "WHERE graph_id = $1 ORDER BY id ASC",
                graph_id,
            ):
                yield EvolutionEvent(graph_id=graph_id, **dict(row))

    def read_trajectories(self, graph_id: str, split: str) -> AsyncIterator[Trajectory]:
        """Return an async iterator over trajectories."""
        return self.read_trajectories_impl(graph_id, split)

    async def read_trajectories_impl(self, graph_id: str, split: str) -> AsyncIterator[Trajectory]:
        """Yield trajectories oldest first using a server-side cursor."""
        StorageComponent.validate(split, field="split")
        pool = await self._get_pool()
        async with pool.acquire() as conn, conn.transaction():
            async for row in conn.cursor(
                "SELECT body FROM methodos_trajectories WHERE graph_id = $1 AND split = $2 ORDER BY ts ASC",
                graph_id,
                split,
            ):
                record = json.loads(row["body"])
                yield Trajectory(
                    task=Task(query=record["task_query"]),
                    steps=tuple((s[0], s[1]) for s in record["steps"]),
                    score=record["score"],
                )


# ----------------------------------------------------------------------------
# Factory
# ----------------------------------------------------------------------------


def build_repository() -> Repository:
    """Construct the configured Repository from environment variables.

    Env vars:
        PGRAPH_BACKEND: "sqlite" (default), "filesystem", or "postgres"
        PGRAPH_HOME: data root (default: ~/.methodos)
        PGRAPH_POSTGRES_DSN: asyncpg DSN when PGRAPH_BACKEND=postgres
        PGRAPH_VEC: "1" to enable sqlite-vec (default: disabled)
        PGRAPH_VEC_DIM: embedding dimension when PGRAPH_VEC=1 (default: 1536)
    """
    backend = os.environ.get("PGRAPH_BACKEND", "sqlite").lower()
    home = Path(os.environ.get("PGRAPH_HOME", Path.home() / ".methodos")).expanduser()
    home.mkdir(parents=True, exist_ok=True)

    if backend == "filesystem":
        return FilesystemRepository(root=home)

    if backend == "sqlite":
        db_path = home / "methodos.db"
        vector_index: VectorIndex = SilentVectorIndex()
        if os.environ.get("PGRAPH_VEC") == "1":
            dim = int(os.environ.get("PGRAPH_VEC_DIM", "1536"))
            vector_index = SqliteVecIndex(db_path=db_path, dim=dim)
        return SQLiteRepository(db_path=db_path, vector_index=vector_index)

    if backend == "postgres":
        dsn = os.environ.get("PGRAPH_POSTGRES_DSN", "").strip()
        if not dsn:
            raise ValueError("PGRAPH_POSTGRES_DSN is required when PGRAPH_BACKEND=postgres")
        return PostgresRepository(dsn=dsn)

    raise ValueError(f"unknown PGRAPH_BACKEND: {backend!r}")


__all__ = [
    "BackupStore",
    "CorruptRecordError",
    "EvolutionEvent",
    "FilesystemRepository",
    "GraphAlreadyExistsError",
    "GraphRevisionConflictError",
    "PostgresRepository",
    "RateLimiter",
    "Repository",
    "SQLiteRepository",
    "ScoredMatch",
    "SilentVectorIndex",
    "SqliteVecIndex",
    "StorageComponent",
    "Task",
    "Trajectory",
    "VectorIndex",
    "build_repository",
]

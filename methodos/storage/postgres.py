"""Pooled Postgres graph store for horizontally scaled service deployments.

`PostgresRepository` keeps graphs, snapshots, trajectories, evolution events
and shared rate-limit windows in `methodos_*` tables. The pool, schema
statements and versioned migrations are owned by
`methodos.storage.backends.PostgresPool`, which opens lazily on first use, so
constructing a repository never touches the network. Selected with
`PGRAPH_BACKEND=postgres`; requires the `methodos[postgres]` extra.
"""

from __future__ import annotations

import math
import time
from collections.abc import AsyncIterator
from typing import ClassVar

import structlog

from methodos.domain.schema import ProceduralGraph
from methodos.migrations import Migration, MigrationRunner
from methodos.storage.backends import ASYNCPG, PostgresPool
from methodos.storage.contracts import (
    EvolutionEvent,
    GraphAlreadyExistsError,
    GraphRevisionConflictError,
    StorageComponent,
    Trajectory,
)
from methodos.storage.tracing import StorageTracer

__all__ = [
    "POSTGRES_MIGRATIONS",
    "POSTGRES_SCHEMA",
    "PostgresRepository",
]

logger = structlog.get_logger(__name__)

POSTGRES_MIGRATIONS = MigrationRunner((Migration(version=1, statements=()),))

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


class PostgresRepository:
    """`Repository` and `RateLimiter` backed by a pooled Postgres database.

    Attributes:
        postgres: Lazily opened pool that applies the schema on first use.
        dsn: asyncpg connection string, shared with Postgres token budgets.
        RATE_LIMIT_WINDOW_SECONDS: Length of one rate-limit window.
        tracer: Opens a span around every graph operation.
    """

    RATE_LIMIT_WINDOW_SECONDS: ClassVar[float] = 60.0
    tracer: ClassVar[StorageTracer] = StorageTracer("postgres")

    def __init__(self, *, dsn: str, min_size: int = 1, max_size: int = 10) -> None:
        """Configure a pooled repository without opening network connections.

        Args:
            dsn: asyncpg connection string; must not be blank.
            min_size: Minimum pooled connections (at least 1).
            max_size: Maximum pooled connections (at least `min_size`).

        Raises:
            ValueError: If the DSN is blank or the pool sizes are inconsistent.
        """
        self.postgres = PostgresPool(
            dsn=dsn,
            min_size=min_size,
            max_size=max_size,
            statements=(POSTGRES_SCHEMA,),
            migrations=POSTGRES_MIGRATIONS,
        )
        self.dsn = dsn

    async def initialize(self) -> None:
        """Open the pool and create or validate the current schema; idempotent."""
        await self.postgres.open()

    async def close(self) -> None:
        """Close the connection pool if it is open; it reopens on next use."""
        await self.postgres.close()

    async def consume_rate_limit(self, key: str, limit: int) -> tuple[bool, int]:
        """Atomically consume a request in a shared one-minute window.

        Creating a bucket for a new key also deletes every other bucket whose
        window has ended, so the table stays bounded by the keys seen in the
        last minute.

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
        pool = await self.postgres.open()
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
                RETURNING window_started, request_count, (xmax = 0) AS created""",
                key,
                now,
            )
            if row["created"]:
                status = await conn.execute(
                    "DELETE FROM methodos_rate_limits WHERE window_started <= $1 AND key <> $2",
                    now - self.RATE_LIMIT_WINDOW_SECONDS,
                    key,
                )
                expired = int(status.rsplit(" ", 1)[-1])
                if expired:
                    logger.debug("rate_limit_buckets_expired", backend="postgres", count=expired)
        window_started = float(row["window_started"])
        request_count = int(row["request_count"])
        retry_after = max(1, math.ceil(window_started + 60 - now))
        allowed = request_count <= limit
        logger.debug(
            "rate_limit_consumed",
            backend="postgres",
            key=key,
            request_count=request_count,
            allowed=allowed,
        )
        return allowed, retry_after

    async def load_graph(self, graph_id: str) -> ProceduralGraph:
        """Load a graph by id.

        Args:
            graph_id: Identifier of the graph.

        Returns:
            The stored graph.

        Raises:
            FileNotFoundError: If the graph does not exist.
        """
        with self.tracer.span("load_graph", graph_id=graph_id):
            pool = await self.postgres.open()
            async with pool.acquire() as conn:
                body = await conn.fetchval(
                    "SELECT body FROM methodos_graphs WHERE id = $1", graph_id
                )
            if body is None:
                raise FileNotFoundError(f"graph {graph_id!r} not found")
            return ProceduralGraph.model_validate_json(body)

    async def save_graph(self, graph: ProceduralGraph) -> None:
        """Upsert a graph and advance its revision atomically.

        Args:
            graph: Graph to store; its `revision` is updated in place.
        """
        with self.tracer.span("save_graph", graph_id=graph.id):
            pool = await self.postgres.open()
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
            logger.info(
                "graph_saved", backend="postgres", graph_id=graph.id, revision=graph.revision
            )

    async def save_graph_if_revision(
        self, graph: ProceduralGraph, expected_revision: int
    ) -> ProceduralGraph:
        """Compare and swap a graph in one Postgres transaction.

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
            pool = await self.postgres.open()
            async with pool.acquire() as conn, conn.transaction():
                current = await conn.fetchrow(
                    "SELECT revision FROM methodos_graphs WHERE id = $1 FOR UPDATE", graph.id
                )
                if current is None:
                    raise FileNotFoundError(f"graph {graph.id!r} not found")
                revision = int(current["revision"])
                if revision != expected_revision:
                    raise GraphRevisionConflictError.detected(
                        backend="postgres",
                        graph_id=graph.id,
                        expected_revision=expected_revision,
                        current_revision=revision,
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
            logger.info(
                "graph_saved", backend="postgres", graph_id=updated.id, revision=updated.revision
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
            pool = await self.postgres.open()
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
            except ASYNCPG.load().exceptions.UniqueViolationError as exc:
                raise GraphAlreadyExistsError(f"graph {graph.id!r} already exists") from exc
            logger.info(
                "graph_created", backend="postgres", graph_id=graph.id, revision=graph.revision
            )

    async def snapshot(self, graph_id: str, tag: str) -> None:
        """Persist a tagged snapshot of the current graph.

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
        """Persist a snapshot in one Postgres transaction.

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
            pool = await self.postgres.open()
            async with pool.acquire() as conn, conn.transaction():
                row = await conn.fetchrow(
                    "SELECT body, revision FROM methodos_graphs WHERE id = $1 FOR UPDATE", graph_id
                )
                if row is None:
                    raise FileNotFoundError(f"graph {graph_id!r} not found")
                revision = int(row["revision"])
                if expected_revision is not None and revision != expected_revision:
                    raise GraphRevisionConflictError.detected(
                        backend="postgres",
                        graph_id=graph_id,
                        expected_revision=expected_revision,
                        current_revision=revision,
                    )
                await conn.execute(
                    """INSERT INTO methodos_snapshots (graph_id, tag, body, ts) VALUES ($1, $2, $3, $4)
                        ON CONFLICT (graph_id, tag) DO UPDATE SET body = EXCLUDED.body, ts = EXCLUDED.ts""",
                    graph_id,
                    tag,
                    row["body"],
                    time.time(),
                )
            logger.info(
                "graph_snapshotted",
                backend="postgres",
                graph_id=graph_id,
                tag=tag,
                revision=revision,
            )

    async def restore_snapshot(
        self,
        graph_id: str,
        tag: str,
        *,
        expected_revision: int | None = None,
    ) -> ProceduralGraph:
        """Restore a tagged snapshot in one Postgres transaction.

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
            pool = await self.postgres.open()
            async with pool.acquire() as conn, conn.transaction():
                current = await conn.fetchrow(
                    "SELECT revision FROM methodos_graphs WHERE id = $1 FOR UPDATE", graph_id
                )
                if current is None:
                    raise FileNotFoundError(f"graph {graph_id!r} not found")
                current_revision = int(current["revision"])
                if expected_revision is not None and current_revision != expected_revision:
                    raise GraphRevisionConflictError.detected(
                        backend="postgres",
                        graph_id=graph_id,
                        expected_revision=expected_revision,
                        current_revision=current_revision,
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
            logger.info(
                "graph_restored",
                backend="postgres",
                graph_id=graph_id,
                tag=tag,
                revision=restored.revision,
            )
            return restored

    async def append_trajectory(self, graph_id: str, split: str, trajectory: Trajectory) -> None:
        """Append a trajectory, enforcing the graph foreign key.

        Args:
            graph_id: Identifier of the graph; must exist.
            split: Trajectory split; validated by `StorageComponent`.
            trajectory: Trajectory to append.

        Raises:
            ValueError: If `split` is not a safe storage name.
        """
        with self.tracer.span("append_trajectory", graph_id=graph_id):
            StorageComponent.validate(split, field="split")
            pool = await self.postgres.open()
            body = trajectory.to_json()
            async with pool.acquire() as conn:
                await conn.execute(
                    "INSERT INTO methodos_trajectories (graph_id, split, score, body, ts) VALUES ($1, $2, $3, $4, $5)",
                    graph_id,
                    split,
                    trajectory.score,
                    body,
                    time.time(),
                )
            logger.debug("trajectory_appended", backend="postgres", graph_id=graph_id, split=split)

    async def append_evolution_event(self, event: EvolutionEvent) -> None:
        """Append an immutable evolution decision.

        Args:
            event: Decision to record; its graph must exist.
        """
        with self.tracer.span("append_evolution_event", graph_id=event.graph_id):
            pool = await self.postgres.open()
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
            logger.debug(
                "evolution_event_appended",
                backend="postgres",
                graph_id=event.graph_id,
                round_index=event.round_index,
                outcome=event.outcome,
            )

    async def read_evolution_events(self, graph_id: str) -> AsyncIterator[EvolutionEvent]:
        """Yield evolution decisions oldest first using a server-side cursor.

        Args:
            graph_id: Identifier of the graph.

        Yields:
            Each recorded decision.
        """
        pool = await self.postgres.open()
        async with pool.acquire() as conn, conn.transaction():
            async for row in conn.cursor(
                "SELECT round_index, outcome, current_score, candidate_score, "
                "edit_count, created_at FROM methodos_evolution_events "
                "WHERE graph_id = $1 ORDER BY id ASC",
                graph_id,
            ):
                yield EvolutionEvent(graph_id=graph_id, **dict(row))

    async def read_trajectories(self, graph_id: str, split: str) -> AsyncIterator[Trajectory]:
        """Yield trajectories oldest first using a server-side cursor.

        Args:
            graph_id: Identifier of the graph.
            split: Trajectory split; validated by `StorageComponent`.

        Yields:
            Each stored trajectory.

        Raises:
            ValueError: If `split` is not a safe storage name.
        """
        StorageComponent.validate(split, field="split")
        pool = await self.postgres.open()
        async with pool.acquire() as conn, conn.transaction():
            async for row in conn.cursor(
                "SELECT body FROM methodos_trajectories WHERE graph_id = $1 AND split = $2 ORDER BY ts ASC",
                graph_id,
                split,
            ):
                yield Trajectory.from_json(row["body"])

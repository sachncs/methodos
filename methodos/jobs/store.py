"""Durable evolution-job stores for host-owned queue runners.

The service deliberately does not choose a queue or worker system. This module
provides the persistence port that a host-owned runner can use to make queued
jobs restart-safe and idempotent without keeping state in process memory.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import structlog

from methodos.jobs.models import (
    JOB_STATUSES,
    EvolutionJob,
    EvolutionJobCounts,
    JobIdempotencyConflictError,
    JobLeaseLostError,
    JobNotFoundError,
    JobQuotaExceededError,
)
from methodos.storage.backends import PostgresPool, SqliteDatabase

__all__ = [
    "JobRequest",
    "JobStore",
    "PostgresEvolutionJobStore",
    "SQLiteEvolutionJobStore",
]

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class JobRequest:
    """A validated request to create an evolution job.

    Attributes:
        graph_id: Graph the evolution runs against.
        k_rounds: Number of evolution rounds requested.
        idempotency_key: Caller-supplied deduplication key, if any.
        tenant_id: Owning tenant, or `None` for unscoped jobs.
        max_active_jobs: Active-job quota for the tenant, if enforced.
        max_active_jobs_per_graph: Active-job quota per graph, if enforced.
    """

    graph_id: str
    k_rounds: int
    idempotency_key: str | None
    tenant_id: str | None = None
    max_active_jobs: int | None = None
    max_active_jobs_per_graph: int | None = None

    def __post_init__(self) -> None:
        """Validate the request fields.

        Raises:
            ValueError: If the graph id is empty, `k_rounds` is not positive or
                a configured quota is not positive.
        """
        if not self.graph_id or self.k_rounds <= 0:
            raise ValueError("graph_id must be non-empty and k_rounds must be positive")
        if self.max_active_jobs is not None and self.max_active_jobs <= 0:
            raise ValueError("max_active_jobs must be positive when configured")
        if self.max_active_jobs_per_graph is not None and self.max_active_jobs_per_graph <= 0:
            raise ValueError("max_active_jobs_per_graph must be positive when configured")

    def fingerprint(self) -> str:
        """Return a stable hash of the request fields protected by a key.

        Returns:
            The hex SHA-256 digest of the canonical JSON of graph, rounds and tenant.
        """
        payload = json.dumps(
            {"graph_id": self.graph_id, "k_rounds": self.k_rounds, "tenant_id": self.tenant_id},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def storage_key(self) -> str | None:
        """Return the idempotency key as stored, prefixed by the tenant when scoped.

        Returns:
            The stored key, or `None` when the request carries no key.
        """
        if self.tenant_id is not None and self.idempotency_key:
            return f"{self.tenant_id}:{self.idempotency_key}"
        return self.idempotency_key


@runtime_checkable
class JobStore(Protocol):
    """Persistence port for evolution-job queue runners.

    Implementations persist jobs durably, fence workers with renewable leases,
    recover abandoned leases and report low-cardinality queue metrics.
    """

    async def create_or_get(
        self,
        *,
        graph_id: str,
        k_rounds: int,
        idempotency_key: str | None,
        tenant_id: str | None = None,
        max_active_jobs: int | None = None,
        max_active_jobs_per_graph: int | None = None,
    ) -> EvolutionJob:
        """Create a job or return the existing job for an idempotency key.

        Args:
            graph_id: Graph the evolution runs against.
            k_rounds: Number of evolution rounds requested.
            idempotency_key: Caller-supplied deduplication key, if any.
            tenant_id: Owning tenant, or `None` for unscoped jobs.
            max_active_jobs: Active-job quota for the tenant, if enforced.
            max_active_jobs_per_graph: Active-job quota per graph, if enforced.

        Returns:
            The new job, or the existing job for the idempotency key.
        """
        ...

    async def get(self, job_id: str) -> EvolutionJob | None:
        """Return a job by id, or `None` when it is unknown.

        Args:
            job_id: Identifier of the job.

        Returns:
            The job, or `None` when it is unknown.
        """
        ...

    async def claim_next(self, *, lease_seconds: float = 300.0) -> EvolutionJob | None:
        """Atomically claim the oldest queued job with a lease.

        Args:
            lease_seconds: Duration of the new worker lease.

        Returns:
            The claimed job, or `None` when no job is queued.
        """
        ...

    async def update(
        self,
        job_id: str,
        *,
        status: str,
        detail: str | None = None,
        lease_token: str | None = None,
    ) -> EvolutionJob:
        """Update status atomically and return the new record.

        Args:
            job_id: Identifier of the job.
            status: New status, one of `JOB_STATUSES`.
            detail: Note describing the transition.
            lease_token: Fencing token required to own the job, if any.

        Returns:
            The updated job.
        """
        ...

    async def renew_lease(
        self, job_id: str, lease_token: str, *, lease_seconds: float
    ) -> EvolutionJob:
        """Extend an owned running-job lease or raise `JobLeaseLostError`.

        Args:
            job_id: Identifier of the job.
            lease_token: Fencing token of the current lease.
            lease_seconds: New lease duration from now.

        Returns:
            The job with its extended lease.
        """
        ...

    async def recover_expired(self, *, max_attempts: int) -> int:
        """Requeue expired jobs or fail them after bounded attempts.

        Args:
            max_attempts: Claims after which an expired job fails instead.

        Returns:
            The number of recovered jobs.
        """
        ...

    async def counts(self) -> EvolutionJobCounts:
        """Return low-cardinality counts by operational state.

        Returns:
            Counts of queued, running and failed jobs.
        """
        ...


class SQLiteEvolutionJobStore:
    """SQLite-backed job store safe across process restarts on one host.

    Every public coroutine runs its blocking SQLite work in a worker thread
    through one of the synchronous `*_sync` methods.

    Attributes:
        database_path: Path of the SQLite database file.
        database: Connection factory and schema helper for that file.
    """

    def __init__(self, database_path: Path) -> None:
        """Open or create the job database.

        Args:
            database_path: Path of the SQLite database file.
        """
        self.database_path = Path(database_path)
        self.database = SqliteDatabase(self.database_path)
        self.ensure_schema()

    def ensure_schema(self) -> None:
        """Create the job table and add columns introduced after it shipped."""
        self.database.apply_schema(
            (
                """
                CREATE TABLE IF NOT EXISTS evolution_jobs (
                    job_id TEXT PRIMARY KEY,
                    graph_id TEXT NOT NULL,
                    k_rounds INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    detail TEXT,
                    idempotency_key TEXT UNIQUE,
                    request_fingerprint TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    attempt_count INTEGER NOT NULL DEFAULT 0,
                    lease_expires_at REAL,
                    lease_token TEXT,
                    tenant_id TEXT
                )
                """,
            ),
            added_columns={
                "evolution_jobs": {
                    "attempt_count": "INTEGER NOT NULL DEFAULT 0",
                    "lease_expires_at": "REAL",
                    "lease_token": "TEXT",
                    "tenant_id": "TEXT",
                }
            },
        )

    @staticmethod
    def record(row: sqlite3.Row) -> EvolutionJob:
        """Convert a database row into the immutable public record.

        Args:
            row: A full `evolution_jobs` row.

        Returns:
            The job record.
        """
        return EvolutionJob(**dict(row))

    async def create_or_get(
        self,
        *,
        graph_id: str,
        k_rounds: int,
        idempotency_key: str | None,
        tenant_id: str | None = None,
        max_active_jobs: int | None = None,
        max_active_jobs_per_graph: int | None = None,
    ) -> EvolutionJob:
        """Create a durable job, atomically deduplicating a supplied key.

        Args:
            graph_id: Graph the evolution runs against.
            k_rounds: Number of evolution rounds requested.
            idempotency_key: Caller-supplied deduplication key, if any.
            tenant_id: Owning tenant, or `None` for unscoped jobs.
            max_active_jobs: Active-job quota for the tenant, if enforced.
            max_active_jobs_per_graph: Active-job quota per graph, if enforced.

        Returns:
            The new job, or the existing job for the idempotency key.

        Raises:
            ValueError: If the request is invalid.
            JobIdempotencyConflictError: If the key was used for another request.
            JobQuotaExceededError: If an active-job quota is reached.
        """
        request = JobRequest(
            graph_id=graph_id,
            k_rounds=k_rounds,
            idempotency_key=idempotency_key,
            tenant_id=tenant_id,
            max_active_jobs=max_active_jobs,
            max_active_jobs_per_graph=max_active_jobs_per_graph,
        )
        return await asyncio.to_thread(self.create_or_get_sync, request)

    def create_or_get_sync(self, request: JobRequest) -> EvolutionJob:
        """Create or fetch a job inside one immediate transaction.

        Args:
            request: The validated job request.

        Returns:
            The new job, or the existing job for the idempotency key.

        Raises:
            JobIdempotencyConflictError: If the key was used for another request.
            JobQuotaExceededError: If an active-job quota is reached.
        """
        fingerprint = request.fingerprint()
        storage_key = request.storage_key()
        now = time.time()
        with self.database.transaction() as connection:
            if storage_key is not None:
                row = connection.execute(
                    "SELECT * FROM evolution_jobs WHERE idempotency_key = ?",
                    (storage_key,),
                ).fetchone()
                if row is not None:
                    if row["request_fingerprint"] != fingerprint:
                        logger.warning(
                            "evolution_job_idempotency_conflict",
                            backend="sqlite",
                            job_id=row["job_id"],
                            tenant_id=request.tenant_id,
                        )
                        raise JobIdempotencyConflictError(
                            "idempotency key was used for a different request"
                        )
                    logger.info(
                        "evolution_job_deduplicated",
                        backend="sqlite",
                        job_id=row["job_id"],
                        tenant_id=request.tenant_id,
                    )
                    return self.record(row)
            if request.max_active_jobs is not None:
                active = connection.execute(
                    "SELECT COUNT(*) FROM evolution_jobs "
                    "WHERE status IN ('queued', 'running') AND tenant_id IS ?",
                    (request.tenant_id,),
                ).fetchone()
                if active is None or int(active[0]) >= request.max_active_jobs:
                    logger.warning(
                        "evolution_job_quota_exceeded",
                        backend="sqlite",
                        scope="tenant",
                        tenant_id=request.tenant_id,
                    )
                    raise JobQuotaExceededError("active evolution-job quota exceeded")
            if request.max_active_jobs_per_graph is not None:
                active = connection.execute(
                    "SELECT COUNT(*) FROM evolution_jobs "
                    "WHERE status IN ('queued', 'running') AND graph_id = ? "
                    "AND tenant_id IS ?",
                    (request.graph_id, request.tenant_id),
                ).fetchone()
                if active is None or int(active[0]) >= request.max_active_jobs_per_graph:
                    logger.warning(
                        "evolution_job_quota_exceeded",
                        backend="sqlite",
                        scope="graph",
                        graph_id=request.graph_id,
                        tenant_id=request.tenant_id,
                    )
                    raise JobQuotaExceededError("active evolution-job quota for graph exceeded")
            job_id = str(uuid.uuid4())
            connection.execute(
                "INSERT INTO evolution_jobs "
                "(job_id, graph_id, k_rounds, status, detail, idempotency_key, "
                "request_fingerprint, created_at, updated_at, attempt_count, "
                "lease_expires_at, lease_token, tenant_id) "
                "VALUES (?, ?, ?, 'queued', NULL, ?, ?, ?, ?, 0, NULL, NULL, ?)",
                (
                    job_id,
                    request.graph_id,
                    request.k_rounds,
                    storage_key,
                    fingerprint,
                    now,
                    now,
                    request.tenant_id,
                ),
            )
            row = connection.execute(
                "SELECT * FROM evolution_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            assert row is not None
            logger.info(
                "evolution_job_created",
                backend="sqlite",
                job_id=job_id,
                graph_id=request.graph_id,
                tenant_id=request.tenant_id,
            )
            return self.record(row)

    async def get(self, job_id: str) -> EvolutionJob | None:
        """Return a durable job record without holding a connection open.

        Args:
            job_id: Identifier of the job.

        Returns:
            The job, or `None` when it is unknown.

        Raises:
            ValueError: If `job_id` is empty.
        """
        if not job_id:
            raise ValueError("job_id must be non-empty")
        return await asyncio.to_thread(self.get_sync, job_id)

    def get_sync(self, job_id: str) -> EvolutionJob | None:
        """Read one job.

        Args:
            job_id: Identifier of the job.

        Returns:
            The job, or `None` when it is unknown.
        """
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT * FROM evolution_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            return None if row is None else self.record(row)

    async def counts(self) -> EvolutionJobCounts:
        """Return queue counts from one consistent SQLite read.

        Returns:
            Counts of queued, running and failed jobs.
        """
        return await asyncio.to_thread(self.counts_sync)

    def counts_sync(self) -> EvolutionJobCounts:
        """Count jobs by status.

        Returns:
            Counts of queued, running and failed jobs.
        """
        with self.database.connect() as connection:
            rows = connection.execute(
                "SELECT status, COUNT(*) AS count FROM evolution_jobs GROUP BY status"
            ).fetchall()
        return EvolutionJobCounts.from_status_counts(
            {str(row["status"]): int(row["count"]) for row in rows}
        )

    async def update(
        self,
        job_id: str,
        *,
        status: str,
        detail: str | None = None,
        lease_token: str | None = None,
    ) -> EvolutionJob:
        """Persist a state transition and return the resulting job.

        Args:
            job_id: Identifier of the job.
            status: New status, one of `JOB_STATUSES`.
            detail: Note describing the transition.
            lease_token: When given, the update applies only to the running
                job leased under this token.

        Returns:
            The updated job.

        Raises:
            ValueError: If `status` is unsupported.
            JobLeaseLostError: If `lease_token` no longer owns the job.
            JobNotFoundError: If the job does not exist.
        """
        if status not in JOB_STATUSES:
            raise ValueError(f"unsupported evolution job status: {status}")
        job = await asyncio.to_thread(self.update_sync, job_id, status, detail, lease_token)
        logger.info("evolution_job_status_updated", backend="sqlite", job_id=job_id, status=status)
        return job

    def update_sync(
        self, job_id: str, status: str, detail: str | None, lease_token: str | None
    ) -> EvolutionJob:
        """Apply a state transition inside one immediate transaction.

        Args:
            job_id: Identifier of the job.
            status: New status.
            detail: Note describing the transition.
            lease_token: Fencing token required to own the job, if any.

        Returns:
            The updated job.

        Raises:
            JobLeaseLostError: If `lease_token` no longer owns the job.
            JobNotFoundError: If the job does not exist.
        """
        with self.database.transaction() as connection:
            now = time.time()
            if lease_token is None:
                cursor = connection.execute(
                    "UPDATE evolution_jobs SET status = ?, detail = ?, updated_at = ?, "
                    "lease_expires_at = NULL, lease_token = NULL WHERE job_id = ?",
                    (status, detail, now, job_id),
                )
            else:
                cursor = connection.execute(
                    "UPDATE evolution_jobs SET status = ?, detail = ?, updated_at = ?, "
                    "lease_expires_at = NULL, lease_token = NULL "
                    "WHERE job_id = ? AND status = 'running' AND lease_token = ?",
                    (status, detail, now, job_id, lease_token),
                )
            if cursor.rowcount != 1:
                if lease_token is not None:
                    logger.warning("evolution_job_lease_lost", backend="sqlite", job_id=job_id)
                    raise JobLeaseLostError(f"lease lost for evolution job {job_id!r}")
                raise JobNotFoundError(f"evolution job {job_id!r} not found")
            row = connection.execute(
                "SELECT * FROM evolution_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            assert row is not None
            return self.record(row)

    async def renew_lease(
        self, job_id: str, lease_token: str, *, lease_seconds: float
    ) -> EvolutionJob:
        """Extend a running lease only for its current owner.

        Args:
            job_id: Identifier of the job.
            lease_token: Fencing token of the current lease.
            lease_seconds: New lease duration from now.

        Returns:
            The job with its extended lease.

        Raises:
            ValueError: If the token is empty or the duration is not positive.
            JobLeaseLostError: If the lease expired or belongs to another owner.
        """
        if not lease_token or lease_seconds <= 0:
            raise ValueError("lease_token must be non-empty and lease_seconds must be positive")
        job = await asyncio.to_thread(self.renew_lease_sync, job_id, lease_token, lease_seconds)
        logger.debug("evolution_job_lease_renewed", backend="sqlite", job_id=job_id)
        return job

    def renew_lease_sync(self, job_id: str, lease_token: str, lease_seconds: float) -> EvolutionJob:
        """Extend a live owned lease.

        Args:
            job_id: Identifier of the job.
            lease_token: Fencing token of the current lease.
            lease_seconds: New lease duration from now.

        Returns:
            The job with its extended lease.

        Raises:
            JobLeaseLostError: If the lease expired or belongs to another owner.
        """
        with self.database.connect() as connection:
            now = time.time()
            cursor = connection.execute(
                "UPDATE evolution_jobs SET updated_at = ?, lease_expires_at = ? "
                "WHERE job_id = ? AND status = 'running' AND lease_token = ? "
                "AND lease_expires_at > ?",
                (now, now + lease_seconds, job_id, lease_token, now),
            )
            if cursor.rowcount != 1:
                logger.warning("evolution_job_lease_lost", backend="sqlite", job_id=job_id)
                raise JobLeaseLostError(f"lease lost for evolution job {job_id!r}")
            row = connection.execute(
                "SELECT * FROM evolution_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            assert row is not None
            return self.record(row)

    async def claim_next(self, *, lease_seconds: float = 300.0) -> EvolutionJob | None:
        """Atomically transition the oldest queued job to `running`.

        Args:
            lease_seconds: Duration of the new worker lease.

        Returns:
            The claimed job, or `None` when no job is queued.

        Raises:
            ValueError: If `lease_seconds` is not positive.
        """
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        return await asyncio.to_thread(self.claim_next_sync, lease_seconds)

    def claim_next_sync(self, lease_seconds: float) -> EvolutionJob | None:
        """Claim the oldest queued job inside one immediate transaction.

        Args:
            lease_seconds: Duration of the new worker lease.

        Returns:
            The claimed job, or `None` when no job is queued.
        """
        with self.database.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM evolution_jobs WHERE status = 'queued' "
                "ORDER BY created_at ASC, job_id ASC LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            lease_token = str(uuid.uuid4())
            connection.execute(
                "UPDATE evolution_jobs SET status = 'running', updated_at = ?, "
                "attempt_count = attempt_count + 1, lease_expires_at = ?, lease_token = ? "
                "WHERE job_id = ? AND status = 'queued'",
                (time.time(), time.time() + lease_seconds, lease_token, row["job_id"]),
            )
            claimed = connection.execute(
                "SELECT * FROM evolution_jobs WHERE job_id = ?", (row["job_id"],)
            ).fetchone()
            assert claimed is not None
            logger.info(
                "evolution_job_claimed",
                backend="sqlite",
                job_id=claimed["job_id"],
                graph_id=claimed["graph_id"],
                attempt_count=claimed["attempt_count"],
            )
            return self.record(claimed)

    async def recover_expired(self, *, max_attempts: int) -> int:
        """Requeue expired jobs or mark them failed after `max_attempts`.

        Args:
            max_attempts: Claims after which an expired job fails instead.

        Returns:
            The number of recovered jobs.

        Raises:
            ValueError: If `max_attempts` is not positive.
        """
        if max_attempts <= 0:
            raise ValueError("max_attempts must be positive")
        return await asyncio.to_thread(self.recover_expired_sync, max_attempts)

    def recover_expired_sync(self, max_attempts: int) -> int:
        """Requeue or fail every running job whose lease has expired.

        Args:
            max_attempts: Claims after which an expired job fails instead.

        Returns:
            The number of recovered jobs.
        """
        with self.database.connect() as connection:
            cursor = connection.execute(
                "UPDATE evolution_jobs SET status = CASE WHEN attempt_count >= ? "
                "THEN 'failed' ELSE 'queued' END, detail = CASE WHEN attempt_count >= ? "
                "THEN 'worker lease expired; retry limit reached' "
                "ELSE 'worker lease expired; retrying' END, updated_at = ?, "
                "lease_expires_at = NULL, lease_token = NULL WHERE status = 'running' "
                "AND lease_expires_at IS NOT NULL AND lease_expires_at <= ?",
                (max_attempts, max_attempts, time.time(), time.time()),
            )
            if cursor.rowcount:
                logger.warning(
                    "evolution_job_leases_recovered",
                    backend="sqlite",
                    count=cursor.rowcount,
                    max_attempts=max_attempts,
                )
            return cursor.rowcount


class PostgresEvolutionJobStore:
    """Postgres-backed job store for horizontally scaled queue runners.

    Attributes:
        postgres: Lazily opened pool that creates the job schema on first use.
    """

    def __init__(self, *, dsn: str, min_size: int = 1, max_size: int = 10) -> None:
        """Configure a pool without opening a network connection.

        Args:
            dsn: asyncpg connection string.
            min_size: Minimum pooled connections.
            max_size: Maximum pooled connections.
        """
        self.postgres = PostgresPool(
            dsn=dsn,
            min_size=min_size,
            max_size=max_size,
            statements=(
                """
                    CREATE TABLE IF NOT EXISTS methodos_evolution_jobs (
                        job_id TEXT PRIMARY KEY,
                        graph_id TEXT NOT NULL,
                        k_rounds INTEGER NOT NULL,
                        status TEXT NOT NULL,
                        detail TEXT,
                        idempotency_key TEXT UNIQUE,
                        request_fingerprint TEXT NOT NULL,
                        created_at DOUBLE PRECISION NOT NULL,
                        updated_at DOUBLE PRECISION NOT NULL,
                        attempt_count INTEGER NOT NULL DEFAULT 0,
                        lease_expires_at DOUBLE PRECISION,
                        lease_token TEXT,
                        tenant_id TEXT
                    )
                    """,
                "ALTER TABLE methodos_evolution_jobs ADD COLUMN IF NOT EXISTS "
                "attempt_count INTEGER NOT NULL DEFAULT 0",
                "ALTER TABLE methodos_evolution_jobs ADD COLUMN IF NOT EXISTS "
                "lease_expires_at DOUBLE PRECISION",
                "ALTER TABLE methodos_evolution_jobs ADD COLUMN IF NOT EXISTS lease_token TEXT",
                "ALTER TABLE methodos_evolution_jobs ADD COLUMN IF NOT EXISTS tenant_id TEXT",
            ),
        )

    async def initialize(self) -> None:
        """Open the pool and create the idempotent job schema."""
        await self.postgres.open()

    async def close(self) -> None:
        """Close the pool if it is open."""
        await self.postgres.close()

    @staticmethod
    def record(row: Any) -> EvolutionJob:
        """Convert an asyncpg record into the shared immutable model.

        Args:
            row: A full `methodos_evolution_jobs` record.

        Returns:
            The job record.
        """
        return EvolutionJob(**dict(row))

    async def create_or_get(
        self,
        *,
        graph_id: str,
        k_rounds: int,
        idempotency_key: str | None,
        tenant_id: str | None = None,
        max_active_jobs: int | None = None,
        max_active_jobs_per_graph: int | None = None,
    ) -> EvolutionJob:
        """Create a job or atomically return the keyed existing job.

        Args:
            graph_id: Graph the evolution runs against.
            k_rounds: Number of evolution rounds requested.
            idempotency_key: Caller-supplied deduplication key, if any.
            tenant_id: Owning tenant, or `None` for unscoped jobs.
            max_active_jobs: Active-job quota for the tenant, if enforced.
            max_active_jobs_per_graph: Active-job quota per graph, if enforced.

        Returns:
            The new job, or the existing job for the idempotency key.

        Raises:
            ValueError: If the request is invalid.
            JobIdempotencyConflictError: If the key was used for another request.
            JobQuotaExceededError: If an active-job quota is reached.
        """
        request = JobRequest(
            graph_id=graph_id,
            k_rounds=k_rounds,
            idempotency_key=idempotency_key,
            tenant_id=tenant_id,
            max_active_jobs=max_active_jobs,
            max_active_jobs_per_graph=max_active_jobs_per_graph,
        )
        fingerprint = request.fingerprint()
        storage_key = request.storage_key()
        pool = await self.postgres.open()
        now = time.time()
        async with pool.acquire() as connection, connection.transaction():
            if storage_key is not None:
                # Serialize callers of the same key: `FOR UPDATE` locks nothing
                # until the row exists, so racing first uses would all insert.
                await connection.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
                    f"idempotency:{storage_key}",
                )
                row = await connection.fetchrow(
                    "SELECT * FROM methodos_evolution_jobs WHERE idempotency_key = $1 FOR UPDATE",
                    storage_key,
                )
                if row is not None:
                    if row["request_fingerprint"] != fingerprint:
                        logger.warning(
                            "evolution_job_idempotency_conflict",
                            backend="postgres",
                            job_id=row["job_id"],
                            tenant_id=tenant_id,
                        )
                        raise JobIdempotencyConflictError(
                            "idempotency key was used for a different request"
                        )
                    logger.info(
                        "evolution_job_deduplicated",
                        backend="postgres",
                        job_id=row["job_id"],
                        tenant_id=tenant_id,
                    )
                    return self.record(row)
            quota_lock_keys: list[str] = []
            if max_active_jobs is not None:
                quota_lock_keys.append(f"tenant:{tenant_id or '<unscoped>'}")
            if max_active_jobs_per_graph is not None:
                quota_lock_keys.append(f"graph:{tenant_id or '<unscoped>'}:{graph_id}")
            for quota_lock_key in sorted(quota_lock_keys):
                await connection.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
                    quota_lock_key,
                )
            if max_active_jobs is not None:
                active = await connection.fetchval(
                    "SELECT COUNT(*) FROM methodos_evolution_jobs "
                    "WHERE status IN ('queued', 'running') "
                    "AND tenant_id IS NOT DISTINCT FROM $1",
                    tenant_id,
                )
                if active is None or int(active) >= max_active_jobs:
                    logger.warning(
                        "evolution_job_quota_exceeded",
                        backend="postgres",
                        scope="tenant",
                        tenant_id=tenant_id,
                    )
                    raise JobQuotaExceededError("active evolution-job quota exceeded")
            if max_active_jobs_per_graph is not None:
                active = await connection.fetchval(
                    "SELECT COUNT(*) FROM methodos_evolution_jobs "
                    "WHERE status IN ('queued', 'running') AND graph_id = $1 "
                    "AND tenant_id IS NOT DISTINCT FROM $2",
                    graph_id,
                    tenant_id,
                )
                if active is None or int(active) >= max_active_jobs_per_graph:
                    logger.warning(
                        "evolution_job_quota_exceeded",
                        backend="postgres",
                        scope="graph",
                        graph_id=graph_id,
                        tenant_id=tenant_id,
                    )
                    raise JobQuotaExceededError("active evolution-job quota for graph exceeded")
            job_id = str(uuid.uuid4())
            row = await connection.fetchrow(
                "INSERT INTO methodos_evolution_jobs "
                "(job_id, graph_id, k_rounds, status, detail, idempotency_key, "
                "request_fingerprint, created_at, updated_at, attempt_count, lease_expires_at, "
                "lease_token, tenant_id) VALUES ($1, $2, $3, 'queued', NULL, $4, $5, $6, $6, 0, NULL, NULL, $7) "
                "RETURNING *",
                job_id,
                graph_id,
                k_rounds,
                storage_key,
                fingerprint,
                now,
                tenant_id,
            )
            assert row is not None
            logger.info(
                "evolution_job_created",
                backend="postgres",
                job_id=job_id,
                graph_id=graph_id,
                tenant_id=tenant_id,
            )
            return self.record(row)

    async def get(self, job_id: str) -> EvolutionJob | None:
        """Return a job by id, or `None` when it is unknown.

        Args:
            job_id: Identifier of the job.

        Returns:
            The job, or `None` when it is unknown.

        Raises:
            ValueError: If `job_id` is empty.
        """
        if not job_id:
            raise ValueError("job_id must be non-empty")
        pool = await self.postgres.open()
        async with pool.acquire() as connection:
            row = await connection.fetchrow(
                "SELECT * FROM methodos_evolution_jobs WHERE job_id = $1", job_id
            )
        return None if row is None else self.record(row)

    async def counts(self) -> EvolutionJobCounts:
        """Return queue counts from a shared Postgres read.

        Returns:
            Counts of queued, running and failed jobs.
        """
        pool = await self.postgres.open()
        async with pool.acquire() as connection:
            rows = await connection.fetch(
                "SELECT status, COUNT(*) AS count FROM methodos_evolution_jobs GROUP BY status"
            )
        return EvolutionJobCounts.from_status_counts(
            {str(row["status"]): int(row["count"]) for row in rows}
        )

    async def claim_next(self, *, lease_seconds: float = 300.0) -> EvolutionJob | None:
        """Claim one queued job using row locks across workers.

        Args:
            lease_seconds: Duration of the new worker lease.

        Returns:
            The claimed job, or `None` when no job is queued.

        Raises:
            ValueError: If `lease_seconds` is not positive.
        """
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        pool = await self.postgres.open()
        async with pool.acquire() as connection, connection.transaction():
            row = await connection.fetchrow(
                "SELECT * FROM methodos_evolution_jobs WHERE status = 'queued' "
                "ORDER BY created_at ASC, job_id ASC FOR UPDATE SKIP LOCKED LIMIT 1"
            )
            if row is None:
                return None
            lease_token = str(uuid.uuid4())
            updated = await connection.fetchrow(
                "UPDATE methodos_evolution_jobs SET status = 'running', updated_at = $1, "
                "attempt_count = attempt_count + 1, lease_expires_at = $2, lease_token = $3 "
                "WHERE job_id = $4 AND status = 'queued' RETURNING *",
                time.time(),
                time.time() + lease_seconds,
                lease_token,
                row["job_id"],
            )
            assert updated is not None
            logger.info(
                "evolution_job_claimed",
                backend="postgres",
                job_id=updated["job_id"],
                graph_id=updated["graph_id"],
                attempt_count=updated["attempt_count"],
            )
            return self.record(updated)

    async def recover_expired(self, *, max_attempts: int) -> int:
        """Requeue expired jobs or mark them failed after `max_attempts`.

        Args:
            max_attempts: Claims after which an expired job fails instead.

        Returns:
            The number of recovered jobs.

        Raises:
            ValueError: If `max_attempts` is not positive.
        """
        if max_attempts <= 0:
            raise ValueError("max_attempts must be positive")
        pool = await self.postgres.open()
        async with pool.acquire() as connection:
            result = await connection.execute(
                "UPDATE methodos_evolution_jobs SET status = CASE WHEN attempt_count >= $1 "
                "THEN 'failed' ELSE 'queued' END, detail = CASE WHEN attempt_count >= $1 "
                "THEN 'worker lease expired; retry limit reached' "
                "ELSE 'worker lease expired; retrying' END, updated_at = $2, "
                "lease_expires_at = NULL, lease_token = NULL WHERE status = 'running' "
                "AND lease_expires_at IS NOT NULL AND lease_expires_at <= $2",
                max_attempts,
                time.time(),
            )
        recovered = int(result.split()[-1])
        if recovered:
            logger.warning(
                "evolution_job_leases_recovered",
                backend="postgres",
                count=recovered,
                max_attempts=max_attempts,
            )
        return recovered

    async def update(
        self,
        job_id: str,
        *,
        status: str,
        detail: str | None = None,
        lease_token: str | None = None,
    ) -> EvolutionJob:
        """Persist a state transition and return the resulting job.

        Args:
            job_id: Identifier of the job.
            status: New status, one of `JOB_STATUSES`.
            detail: Note describing the transition.
            lease_token: When given, the update applies only to the running
                job leased under this token.

        Returns:
            The updated job.

        Raises:
            ValueError: If `status` is unsupported.
            JobLeaseLostError: If `lease_token` no longer owns the job.
            JobNotFoundError: If the job does not exist.
        """
        if status not in JOB_STATUSES:
            raise ValueError(f"unsupported evolution job status: {status}")
        pool = await self.postgres.open()
        async with pool.acquire() as connection:
            if lease_token is None:
                row = await connection.fetchrow(
                    "UPDATE methodos_evolution_jobs SET status = $1, detail = $2, "
                    "updated_at = $3, lease_expires_at = NULL, lease_token = NULL "
                    "WHERE job_id = $4 RETURNING *",
                    status,
                    detail,
                    time.time(),
                    job_id,
                )
            else:
                row = await connection.fetchrow(
                    "UPDATE methodos_evolution_jobs SET status = $1, detail = $2, "
                    "updated_at = $3, lease_expires_at = NULL, lease_token = NULL "
                    "WHERE job_id = $4 AND status = 'running' AND lease_token = $5 RETURNING *",
                    status,
                    detail,
                    time.time(),
                    job_id,
                    lease_token,
                )
        if row is None:
            if lease_token is not None:
                logger.warning("evolution_job_lease_lost", backend="postgres", job_id=job_id)
                raise JobLeaseLostError(f"lease lost for evolution job {job_id!r}")
            raise JobNotFoundError(f"evolution job {job_id!r} not found")
        logger.info(
            "evolution_job_status_updated", backend="postgres", job_id=job_id, status=status
        )
        return self.record(row)

    async def renew_lease(
        self, job_id: str, lease_token: str, *, lease_seconds: float
    ) -> EvolutionJob:
        """Extend a running lease only for its current owner.

        Args:
            job_id: Identifier of the job.
            lease_token: Fencing token of the current lease.
            lease_seconds: New lease duration from now.

        Returns:
            The job with its extended lease.

        Raises:
            ValueError: If the token is empty or the duration is not positive.
            JobLeaseLostError: If the lease expired or belongs to another owner.
        """
        if not lease_token or lease_seconds <= 0:
            raise ValueError("lease_token must be non-empty and lease_seconds must be positive")
        pool = await self.postgres.open()
        now = time.time()
        async with pool.acquire() as connection:
            row = await connection.fetchrow(
                "UPDATE methodos_evolution_jobs SET updated_at = $1, lease_expires_at = $2 "
                "WHERE job_id = $3 AND status = 'running' AND lease_token = $4 "
                "AND lease_expires_at > $1 RETURNING *",
                now,
                now + lease_seconds,
                job_id,
                lease_token,
            )
        if row is None:
            logger.warning("evolution_job_lease_lost", backend="postgres", job_id=job_id)
            raise JobLeaseLostError(f"lease lost for evolution job {job_id!r}")
        logger.debug("evolution_job_lease_renewed", backend="postgres", job_id=job_id)
        return self.record(row)

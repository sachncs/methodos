"""Circuit breakers that shed provider calls after repeated failures.

Every breaker implements the single :class:`CircuitBreaker` protocol, so
:class:`~methodos.llm.LiteLLMClient` drives the in-memory, SQLite and Postgres
breakers the same way.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Protocol, runtime_checkable

import structlog

from methodos.storage.backends import PostgresPool, SqliteDatabase

__all__ = [
    "CircuitBreaker",
    "InMemoryCircuitBreaker",
    "PostgresCircuitBreaker",
    "SQLiteCircuitBreaker",
]

logger = structlog.get_logger(__name__)


@runtime_checkable
class CircuitBreaker(Protocol):
    """Contract every circuit breaker satisfies."""

    async def allow_request_async(self) -> bool:
        """Atomically allow a normal request or one half-open probe.

        Returns:
            True when the call may proceed.
        """
        ...

    async def record_success_async(self) -> None:
        """Close the circuit after a successful provider call."""
        ...

    async def record_failure_async(self) -> None:
        """Record a provider failure and possibly open the circuit."""
        ...


class InMemoryCircuitBreaker:
    """Small process-local circuit breaker for one upstream provider.

    The breaker is deliberately dependency-free. Deployments with multiple
    workers should use :class:`SQLiteCircuitBreaker` or
    :class:`PostgresCircuitBreaker`; this local guard still prevents one worker
    from retrying a failing provider indefinitely.
    """

    def __init__(
        self,
        *,
        failure_threshold: int = 5,
        recovery_seconds: float = 30.0,
    ) -> None:
        """Initialize the breaker with bounded failure and recovery values.

        Args:
            failure_threshold: Consecutive failures that open the circuit.
            recovery_seconds: Seconds the circuit stays open before a probe.

        Raises:
            ValueError: If a value is not positive.
        """
        if failure_threshold <= 0:
            raise ValueError("failure_threshold must be positive")
        if recovery_seconds <= 0:
            raise ValueError("recovery_seconds must be positive")
        self.failure_threshold = failure_threshold
        self.recovery_seconds = recovery_seconds
        self.failure_count = 0
        self.opened_at: float | None = None

    @property
    def is_open(self) -> bool:
        """Return whether calls should currently be shed."""
        if self.opened_at is None:
            return False
        return time.monotonic() - self.opened_at < self.recovery_seconds

    async def allow_request_async(self) -> bool:
        """Allow a normal or one half-open probe request.

        Returns:
            True when the call may proceed.
        """
        if self.opened_at is None:
            return True
        if time.monotonic() - self.opened_at >= self.recovery_seconds:
            self.opened_at = None
            logger.info("circuit_breaker_half_opened", backend="memory")
            return True
        return False

    async def record_success_async(self) -> None:
        """Close the circuit and clear consecutive failures."""
        if self.failure_count or self.opened_at is not None:
            logger.info(
                "circuit_breaker_closed", backend="memory", failure_count=self.failure_count
            )
        self.failure_count = 0
        self.opened_at = None

    async def record_failure_async(self) -> None:
        """Count a failed upstream call and open at the threshold."""
        self.failure_count += 1
        if self.failure_count >= self.failure_threshold:
            self.opened_at = time.monotonic()
            logger.warning(
                "circuit_breaker_opened",
                backend="memory",
                failure_count=self.failure_count,
                failure_threshold=self.failure_threshold,
            )


class SQLiteCircuitBreaker:
    """SQLite-backed circuit breaker with a single half-open probe lease."""

    def __init__(
        self,
        *,
        database_path: Path,
        key: str,
        failure_threshold: int = 5,
        recovery_seconds: float = 30.0,
    ) -> None:
        """Initialize a durable breaker identified by `key`.

        Args:
            database_path: SQLite database file.
            key: Breaker identity, shared by every worker using it.
            failure_threshold: Consecutive failures that open the circuit.
            recovery_seconds: Seconds the circuit stays open before a probe.

        Raises:
            ValueError: If `key` is empty or a value is not positive.
        """
        if not key:
            raise ValueError("key must not be empty")
        if failure_threshold <= 0:
            raise ValueError("failure_threshold must be positive")
        if recovery_seconds <= 0:
            raise ValueError("recovery_seconds must be positive")
        self.database_path = Path(database_path)
        self.database = SqliteDatabase(self.database_path)
        self.key = key
        self.failure_threshold = failure_threshold
        self.recovery_seconds = recovery_seconds
        self.ensure_schema()

    def ensure_schema(self) -> None:
        """Create the durable breaker table if needed."""
        self.database.apply_schema(
            (
                "CREATE TABLE IF NOT EXISTS circuit_breakers ("
                "key TEXT PRIMARY KEY, failure_count INTEGER NOT NULL, "
                "opened_at REAL, probe_until REAL)",
            )
        )

    async def allow_request_async(self) -> bool:
        """Atomically allow one request or half-open recovery probe.

        Returns:
            True when the call may proceed.
        """
        return await asyncio.to_thread(self.allow_request_blocking)

    async def record_success_async(self) -> None:
        """Close and reset the durable circuit."""
        await asyncio.to_thread(self.record_success_blocking)

    async def record_failure_async(self) -> None:
        """Increment failures and open the circuit at the threshold."""
        await asyncio.to_thread(self.record_failure_blocking)

    def allow_request_blocking(self) -> bool:
        """Run the allow-request transaction on the calling thread.

        Returns:
            True when the call may proceed.
        """
        now = time.time()
        with self.database.transaction() as connection:
            row = connection.execute(
                "SELECT failure_count, opened_at, probe_until FROM circuit_breakers WHERE key = ?",
                (self.key,),
            ).fetchone()
            if row is None:
                connection.execute(
                    "INSERT INTO circuit_breakers "
                    "(key, failure_count, opened_at, probe_until) VALUES (?, 0, NULL, NULL)",
                    (self.key,),
                )
                allowed = True
            elif row[1] is None:
                allowed = True
            elif now - float(row[1]) < self.recovery_seconds or (
                row[2] is not None and now < float(row[2])
            ):
                allowed = False
            else:
                connection.execute(
                    "UPDATE circuit_breakers SET probe_until = ? WHERE key = ?",
                    (now + self.recovery_seconds, self.key),
                )
                logger.info("circuit_breaker_half_opened", backend="sqlite", key=self.key)
                allowed = True
            return allowed

    def record_success_blocking(self) -> None:
        """Persist a closed, reset circuit on the calling thread."""
        with self.database.transaction() as connection:
            previous = connection.execute(
                "SELECT failure_count, opened_at FROM circuit_breakers WHERE key = ?",
                (self.key,),
            ).fetchone()
            connection.execute(
                "INSERT INTO circuit_breakers (key, failure_count, opened_at, probe_until) "
                "VALUES (?, 0, NULL, NULL) ON CONFLICT(key) DO UPDATE SET "
                "failure_count = excluded.failure_count, opened_at = excluded.opened_at, "
                "probe_until = excluded.probe_until",
                (self.key,),
            )
        if previous is not None and (previous[0] or previous[1] is not None):
            logger.info(
                "circuit_breaker_closed", backend="sqlite", key=self.key, failure_count=previous[0]
            )

    def record_failure_blocking(self) -> None:
        """Run the record-failure transaction on the calling thread."""
        now = time.time()
        with self.database.transaction() as connection:
            row = connection.execute(
                "SELECT failure_count FROM circuit_breakers WHERE key = ?",
                (self.key,),
            ).fetchone()
            failures = (0 if row is None else int(row[0])) + 1
            opened_at = now if failures >= self.failure_threshold else None
            connection.execute(
                "INSERT INTO circuit_breakers "
                "(key, failure_count, opened_at, probe_until) VALUES (?, ?, ?, NULL) "
                "ON CONFLICT(key) DO UPDATE SET failure_count = excluded.failure_count, "
                "opened_at = excluded.opened_at, probe_until = NULL",
                (self.key, failures, opened_at),
            )
        if opened_at is not None:
            logger.warning(
                "circuit_breaker_opened",
                backend="sqlite",
                key=self.key,
                failure_count=failures,
                failure_threshold=self.failure_threshold,
            )


class PostgresCircuitBreaker:
    """Postgres-backed circuit breaker for horizontally scaled workers."""

    def __init__(
        self,
        *,
        dsn: str,
        key: str,
        failure_threshold: int = 5,
        recovery_seconds: float = 30.0,
        min_size: int = 1,
        max_size: int = 10,
    ) -> None:
        """Configure a lazy pooled breaker.

        Args:
            dsn: Postgres connection string.
            key: Breaker identity, shared by every worker using it.
            failure_threshold: Consecutive failures that open the circuit.
            recovery_seconds: Seconds the circuit stays open before a probe.
            min_size: Minimum pool size.
            max_size: Maximum pool size.

        Raises:
            ValueError: If `key` is empty, a value is not positive or the pool
                settings are invalid.
        """
        if not key:
            raise ValueError("key must not be empty")
        if failure_threshold <= 0:
            raise ValueError("failure_threshold must be positive")
        if recovery_seconds <= 0:
            raise ValueError("recovery_seconds must be positive")
        self.postgres = PostgresPool(
            dsn=dsn,
            min_size=min_size,
            max_size=max_size,
            statements=(
                "CREATE TABLE IF NOT EXISTS methodos_circuit_breakers ("
                "key TEXT PRIMARY KEY, failure_count INTEGER NOT NULL, "
                "opened_at DOUBLE PRECISION, probe_until DOUBLE PRECISION)",
            ),
        )
        self.key = key
        self.failure_threshold = failure_threshold
        self.recovery_seconds = recovery_seconds

    async def close(self) -> None:
        """Close the optional connection pool."""
        await self.postgres.close()

    async def allow_request_async(self) -> bool:
        """Atomically allow a request or one half-open probe.

        Returns:
            True when the call may proceed.
        """
        pool = await self.postgres.open()
        now = time.time()
        async with pool.acquire() as connection, connection.transaction():
            row = await connection.fetchrow(
                "SELECT failure_count, opened_at, probe_until "
                "FROM methodos_circuit_breakers WHERE key = $1 FOR UPDATE",
                self.key,
            )
            if row is None:
                await connection.execute(
                    "INSERT INTO methodos_circuit_breakers "
                    "(key, failure_count, opened_at, probe_until) VALUES ($1, 0, NULL, NULL)",
                    self.key,
                )
                return True
            if row["opened_at"] is None:
                return True
            if now - float(row["opened_at"]) < self.recovery_seconds:
                return False
            if row["probe_until"] is not None and now < float(row["probe_until"]):
                return False
            await connection.execute(
                "UPDATE methodos_circuit_breakers SET probe_until = $1 WHERE key = $2",
                now + self.recovery_seconds,
                self.key,
            )
        logger.info("circuit_breaker_half_opened", backend="postgres", key=self.key)
        return True

    async def record_success_async(self) -> None:
        """Close and reset the durable circuit."""
        pool = await self.postgres.open()
        async with pool.acquire() as connection, connection.transaction():
            previous = await connection.fetchrow(
                "SELECT failure_count, opened_at FROM methodos_circuit_breakers "
                "WHERE key = $1 FOR UPDATE",
                self.key,
            )
            await connection.execute(
                "INSERT INTO methodos_circuit_breakers (key, failure_count, opened_at, probe_until) "
                "VALUES ($1, 0, NULL, NULL) ON CONFLICT (key) DO UPDATE SET "
                "failure_count = 0, opened_at = NULL, probe_until = NULL",
                self.key,
            )
        if previous is not None and (
            previous["failure_count"] or previous["opened_at"] is not None
        ):
            logger.info(
                "circuit_breaker_closed",
                backend="postgres",
                key=self.key,
                failure_count=previous["failure_count"],
            )

    async def record_failure_async(self) -> None:
        """Increment failures and open at the configured threshold."""
        pool = await self.postgres.open()
        now = time.time()
        async with pool.acquire() as connection, connection.transaction():
            row = await connection.fetchrow(
                "SELECT failure_count FROM methodos_circuit_breakers WHERE key = $1 FOR UPDATE",
                self.key,
            )
            failures = (0 if row is None else int(row["failure_count"])) + 1
            opened_at = now if failures >= self.failure_threshold else None
            await connection.execute(
                "INSERT INTO methodos_circuit_breakers "
                "(key, failure_count, opened_at, probe_until) VALUES ($1, $2, $3, NULL) "
                "ON CONFLICT (key) DO UPDATE SET failure_count = $2, opened_at = $3, "
                "probe_until = NULL",
                self.key,
                failures,
                opened_at,
            )
        if opened_at is not None:
            logger.warning(
                "circuit_breaker_opened",
                backend="postgres",
                key=self.key,
                failure_count=failures,
                failure_threshold=self.failure_threshold,
            )

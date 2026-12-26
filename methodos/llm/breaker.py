"""Circuit breakers that shed provider calls after repeated failures.

Every breaker implements the single :class:`CircuitBreaker` protocol, so
:class:`~methodos.llm.LiteLLMClient` drives the in-memory, SQLite and Postgres
breakers the same way.
"""

from __future__ import annotations

import asyncio
import sqlite3
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import structlog

from methodos.storage.backends import PostgresPool, SqliteDatabase

__all__ = [
    "BreakerDecision",
    "BreakerPolicy",
    "BreakerState",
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

    async def close(self) -> None:
        """Release any resources the breaker owns, such as a connection pool."""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class BreakerState:
    """Stored state of one circuit, whatever backend holds it.

    Attributes:
        failure_count: Consecutive failures since the last success.
        opened_at: When the circuit opened, or `None` while it is closed.
        probe_until: When the outstanding half-open probe lease expires, or
            `None` when no probe is in flight.
    """

    failure_count: int = 0
    opened_at: float | None = None
    probe_until: float | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class BreakerDecision:
    """Outcome of asking a circuit whether one request may proceed.

    Attributes:
        allowed: Whether the request may proceed.
        state: The state to store after the decision.
        half_opened: Whether the decision granted a new half-open probe lease.
    """

    allowed: bool
    state: BreakerState
    half_opened: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class BreakerPolicy:
    """The closed, open and half-open transitions every breaker shares.

    A closed circuit admits every request. After `failure_threshold`
    consecutive failures it opens and sheds requests for `recovery_seconds`.
    The first request after that window takes a probe lease that lasts
    another `recovery_seconds`; every other request is shed until the probe
    records a result or its lease expires.

    Attributes:
        failure_threshold: Consecutive failures that open the circuit.
        recovery_seconds: Seconds the circuit stays open before a probe, and
            the length of a probe lease.
    """

    failure_threshold: int = 5
    recovery_seconds: float = 30.0

    def __post_init__(self) -> None:
        """Validate positive thresholds.

        Raises:
            ValueError: If a value is not positive.
        """
        if self.failure_threshold <= 0:
            raise ValueError("failure_threshold must be positive")
        if self.recovery_seconds <= 0:
            raise ValueError("recovery_seconds must be positive")

    def admit(self, state: BreakerState, now: float) -> BreakerDecision:
        """Decide whether a request may proceed at `now`.

        Args:
            state: The circuit's current state.
            now: The current time on the backend's clock.

        Returns:
            The decision and the state to store.
        """
        if state.opened_at is None:
            return BreakerDecision(allowed=True, state=state)
        recovering = now - state.opened_at < self.recovery_seconds
        probing = state.probe_until is not None and now < state.probe_until
        if recovering or probing:
            return BreakerDecision(allowed=False, state=state)
        leased = replace(state, probe_until=now + self.recovery_seconds)
        return BreakerDecision(allowed=True, state=leased, half_opened=True)

    def after_failure(self, state: BreakerState, now: float) -> BreakerState:
        """Return the state after one failed provider call.

        Args:
            state: The circuit's current state.
            now: The current time on the backend's clock.

        Returns:
            The state with one more failure, open at the threshold.
        """
        failures = state.failure_count + 1
        opened_at = now if failures >= self.failure_threshold else None
        return BreakerState(failure_count=failures, opened_at=opened_at)

    @staticmethod
    def after_success() -> BreakerState:
        """Return the closed, reset state after a successful provider call.

        Returns:
            A closed state with no failures.
        """
        return BreakerState()


class InMemoryCircuitBreaker:
    """Small process-local circuit breaker for one upstream provider.

    The breaker is deliberately dependency-free. Deployments with multiple
    workers should use :class:`SQLiteCircuitBreaker` or
    :class:`PostgresCircuitBreaker`; this local guard still prevents one worker
    from retrying a failing provider indefinitely. Like the durable breakers
    it admits a single half-open probe at a time.

    Attributes:
        policy: The shared state transitions and thresholds.
        failure_count: Consecutive failures since the last success.
        opened_at: Monotonic time the circuit opened, or `None` while closed.
        probe_until: Monotonic expiry of the outstanding probe lease, if any.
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
        self.policy = BreakerPolicy(
            failure_threshold=failure_threshold, recovery_seconds=recovery_seconds
        )
        self.failure_count = 0
        self.opened_at: float | None = None
        self.probe_until: float | None = None

    @property
    def state(self) -> BreakerState:
        """Return the breaker's current state."""
        return BreakerState(
            failure_count=self.failure_count,
            opened_at=self.opened_at,
            probe_until=self.probe_until,
        )

    def store(self, state: BreakerState) -> None:
        """Replace the breaker's current state.

        Args:
            state: The state to keep.
        """
        self.failure_count = state.failure_count
        self.opened_at = state.opened_at
        self.probe_until = state.probe_until

    async def close(self) -> None:
        """Release nothing; the breaker owns no resources."""

    async def allow_request_async(self) -> bool:
        """Allow a normal request or one half-open probe.

        Returns:
            True when the call may proceed.
        """
        decision = self.policy.admit(self.state, time.monotonic())
        self.store(decision.state)
        if decision.half_opened:
            logger.info("circuit_breaker_half_opened", backend="memory")
        return decision.allowed

    async def record_success_async(self) -> None:
        """Close the circuit and clear consecutive failures."""
        if self.failure_count or self.opened_at is not None:
            logger.info(
                "circuit_breaker_closed", backend="memory", failure_count=self.failure_count
            )
        self.store(self.policy.after_success())

    async def record_failure_async(self) -> None:
        """Count a failed upstream call and open at the threshold."""
        state = self.policy.after_failure(self.state, time.monotonic())
        self.store(state)
        if state.opened_at is not None:
            logger.warning(
                "circuit_breaker_opened",
                backend="memory",
                failure_count=state.failure_count,
                failure_threshold=self.policy.failure_threshold,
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
        self.policy = BreakerPolicy(
            failure_threshold=failure_threshold, recovery_seconds=recovery_seconds
        )
        self.database_path = Path(database_path)
        self.database = SqliteDatabase(self.database_path)
        self.key = key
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

    async def close(self) -> None:
        """Release nothing; every transaction opens its own connection."""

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

    def load(self, connection: sqlite3.Connection) -> BreakerState | None:
        """Read the stored state inside the caller's transaction.

        Args:
            connection: Connection holding an open write transaction.

        Returns:
            The stored state, or `None` when the key has no row yet.
        """
        row = connection.execute(
            "SELECT failure_count, opened_at, probe_until FROM circuit_breakers WHERE key = ?",
            (self.key,),
        ).fetchone()
        if row is None:
            return None
        return BreakerState(failure_count=int(row[0]), opened_at=row[1], probe_until=row[2])

    def save(self, connection: sqlite3.Connection, state: BreakerState) -> None:
        """Write `state` inside the caller's transaction.

        Args:
            connection: Connection holding an open write transaction.
            state: The state to store.
        """
        connection.execute(
            "INSERT INTO circuit_breakers (key, failure_count, opened_at, probe_until) "
            "VALUES (?, ?, ?, ?) ON CONFLICT(key) DO UPDATE SET "
            "failure_count = excluded.failure_count, opened_at = excluded.opened_at, "
            "probe_until = excluded.probe_until",
            (self.key, state.failure_count, state.opened_at, state.probe_until),
        )

    def allow_request_blocking(self) -> bool:
        """Run the allow-request transaction on the calling thread.

        Returns:
            True when the call may proceed.
        """
        with self.database.transaction() as connection:
            stored = self.load(connection)
            current = stored or BreakerState()
            decision = self.policy.admit(current, time.time())
            if stored is None or decision.state != current:
                self.save(connection, decision.state)
        if decision.half_opened:
            logger.info("circuit_breaker_half_opened", backend="sqlite", key=self.key)
        return decision.allowed

    def record_success_blocking(self) -> None:
        """Persist a closed, reset circuit on the calling thread."""
        with self.database.transaction() as connection:
            previous = self.load(connection)
            self.save(connection, self.policy.after_success())
        if previous is not None and (previous.failure_count or previous.opened_at is not None):
            logger.info(
                "circuit_breaker_closed",
                backend="sqlite",
                key=self.key,
                failure_count=previous.failure_count,
            )

    def record_failure_blocking(self) -> None:
        """Run the record-failure transaction on the calling thread."""
        with self.database.transaction() as connection:
            state = self.policy.after_failure(self.load(connection) or BreakerState(), time.time())
            self.save(connection, state)
        if state.opened_at is not None:
            logger.warning(
                "circuit_breaker_opened",
                backend="sqlite",
                key=self.key,
                failure_count=state.failure_count,
                failure_threshold=self.policy.failure_threshold,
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
        self.policy = BreakerPolicy(
            failure_threshold=failure_threshold, recovery_seconds=recovery_seconds
        )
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

    async def close(self) -> None:
        """Close the optional connection pool."""
        await self.postgres.close()

    async def load(self, connection: Any) -> BreakerState | None:
        """Lock and read the stored state inside the caller's transaction.

        Args:
            connection: asyncpg connection holding an open transaction.

        Returns:
            The stored state, or `None` when the key has no row yet.
        """
        row = await connection.fetchrow(
            "SELECT failure_count, opened_at, probe_until "
            "FROM methodos_circuit_breakers WHERE key = $1 FOR UPDATE",
            self.key,
        )
        if row is None:
            return None
        return BreakerState(
            failure_count=int(row["failure_count"]),
            opened_at=row["opened_at"],
            probe_until=row["probe_until"],
        )

    async def save(self, connection: Any, state: BreakerState) -> None:
        """Write `state` inside the caller's transaction.

        Args:
            connection: asyncpg connection holding an open transaction.
            state: The state to store.
        """
        await connection.execute(
            "INSERT INTO methodos_circuit_breakers (key, failure_count, opened_at, probe_until) "
            "VALUES ($1, $2, $3, $4) ON CONFLICT (key) DO UPDATE SET "
            "failure_count = $2, opened_at = $3, probe_until = $4",
            self.key,
            state.failure_count,
            state.opened_at,
            state.probe_until,
        )

    async def allow_request_async(self) -> bool:
        """Atomically allow a request or one half-open probe.

        Returns:
            True when the call may proceed.
        """
        pool = await self.postgres.open()
        async with pool.acquire() as connection, connection.transaction():
            stored = await self.load(connection)
            current = stored or BreakerState()
            decision = self.policy.admit(current, time.time())
            if stored is None or decision.state != current:
                await self.save(connection, decision.state)
        if decision.half_opened:
            logger.info("circuit_breaker_half_opened", backend="postgres", key=self.key)
        return decision.allowed

    async def record_success_async(self) -> None:
        """Close and reset the durable circuit."""
        pool = await self.postgres.open()
        async with pool.acquire() as connection, connection.transaction():
            previous = await self.load(connection)
            await self.save(connection, self.policy.after_success())
        if previous is not None and (previous.failure_count or previous.opened_at is not None):
            logger.info(
                "circuit_breaker_closed",
                backend="postgres",
                key=self.key,
                failure_count=previous.failure_count,
            )

    async def record_failure_async(self) -> None:
        """Increment failures and open at the configured threshold."""
        pool = await self.postgres.open()
        async with pool.acquire() as connection, connection.transaction():
            previous = await self.load(connection)
            state = self.policy.after_failure(previous or BreakerState(), time.time())
            await self.save(connection, state)
        if state.opened_at is not None:
            logger.warning(
                "circuit_breaker_opened",
                backend="postgres",
                key=self.key,
                failure_count=state.failure_count,
                failure_threshold=self.policy.failure_threshold,
            )

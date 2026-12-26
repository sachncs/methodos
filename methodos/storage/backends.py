"""Shared database plumbing for every SQLite and Postgres backed store.

The graph repositories, the evolution job stores, the token budgets and the
circuit breakers all persist state in the same two engines. This module owns
the parts they have in common, so each store only states its own schema and
queries:

- `OptionalDependency`: loads an optional extra (`asyncpg`, `sqlite_vec`) and
  explains which `methodos[extra]` to install when it is missing.
- `SqliteDatabase`: opens short-lived, contention-safe SQLite connections,
  runs immediate write transactions that commit or roll back as one unit, and
  applies idempotent schema statements, additive column migrations and
  versioned migrations in one such transaction.
- `PostgresPool`: lazily opens one asyncpg pool, applies schema statements and
  versioned migrations once in a transaction serialized by an advisory lock,
  and closes itself if that setup fails.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import sqlite3
from collections.abc import Iterable, Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, ClassVar

import structlog

from methodos.migrations import MigrationRunner

__all__ = [
    "ASYNCPG",
    "SQLITE_VEC",
    "OptionalDependency",
    "PostgresPool",
    "SqliteDatabase",
]

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class OptionalDependency:
    """A module shipped behind a `methodos[extra]` install option.

    Attributes:
        module: Importable module name.
        extra: Name of the package extra that installs it.
        purpose: Human-readable feature the module enables.
    """

    module: str
    extra: str
    purpose: str

    def available(self) -> bool:
        """Return whether the module can be imported.

        Returns:
            `True` when the module is installed.
        """
        return importlib.util.find_spec(self.module) is not None

    def load(self) -> ModuleType:
        """Import and return the module.

        Returns:
            The imported module.

        Raises:
            RuntimeError: If the module is not installed.
        """
        try:
            return importlib.import_module(self.module)
        except ImportError as exc:
            raise RuntimeError(
                f"{self.module} is not installed; install methodos[{self.extra}] "
                f"to enable {self.purpose}"
            ) from exc


ASYNCPG = OptionalDependency(module="asyncpg", extra="postgres", purpose="Postgres")
SQLITE_VEC = OptionalDependency(module="sqlite_vec", extra="vec", purpose="vector search")


@dataclass(frozen=True, slots=True)
class SqliteDatabase:
    """A SQLite file opened through short-lived autocommit connections.

    Connections use WAL journaling and a busy timeout so that several
    processes can share one file. Callers open an explicit `BEGIN IMMEDIATE`
    transaction when they need atomic read-modify-write.

    Attributes:
        path: Database file; its parent directory is created on construction.
        pragmas: Extra `PRAGMA` statements run on every new connection.
        extension: Loadable extension (for example sqlite-vec) to enable.
    """

    path: Path
    pragmas: tuple[str, ...] = ()
    extension: OptionalDependency | None = None
    base_pragmas: tuple[str, ...] = field(
        default=("journal_mode = WAL", "busy_timeout = 5000"), init=False
    )

    def __post_init__(self) -> None:
        """Create the parent directory of the database file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Open a configured connection that is closed when the block exits.

        The connection runs in autocommit mode, gives row access by name and
        has the base and configured pragmas and extension applied. Unlike a
        bare `sqlite3.Connection` used as a context manager, which only
        commits or rolls back, this always closes the connection.

        Yields:
            The open connection.
        """
        with closing(sqlite3.connect(self.path, isolation_level=None)) as connection:
            connection.row_factory = sqlite3.Row
            for pragma in (*self.base_pragmas, *self.pragmas):
                connection.execute(f"PRAGMA {pragma}")
            if self.extension is not None:
                connection.enable_load_extension(True)
                self.extension.load().load(connection)
                connection.enable_load_extension(False)
            yield connection

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Hold one `BEGIN IMMEDIATE` transaction on a fresh connection.

        The transaction commits when the block exits normally and rolls back
        when it raises (including cancellation), and the connection is always
        closed afterwards.

        Yields:
            The connection running the transaction.
        """
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
            except BaseException:
                connection.rollback()
                raise
            connection.commit()

    def apply_schema(
        self,
        statements: Iterable[str],
        *,
        added_columns: Mapping[str, Mapping[str, str]] | None = None,
        migrations: MigrationRunner | None = None,
        metadata_table: str = "schema_meta",
    ) -> None:
        """Create tables idempotently, then add missing columns and migrate.

        Everything runs in one `BEGIN IMMEDIATE` transaction, so concurrent
        processes apply the schema one at a time, each reading the columns
        and the schema version under the write lock, and a failure leaves the
        database untouched.

        Args:
            statements: `CREATE ... IF NOT EXISTS` statements, run in order.
            added_columns: `{table: {column: column_definition}}` for columns
                introduced after the table first shipped.
            migrations: Versioned migrations tracked in `metadata_table`.
            metadata_table: Single-row table holding the schema version.
        """
        with self.transaction() as connection:
            for statement in statements:
                connection.execute(statement)
            for table, columns in (added_columns or {}).items():
                existing = self.column_names(connection, table)
                for column, definition in columns.items():
                    if column not in existing:
                        connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
                        logger.info("sqlite_column_added", table=table, column=column)
            if migrations is not None:
                row = connection.execute(f"SELECT version FROM {metadata_table}").fetchone()
                migrations.apply_sqlite(
                    connection,
                    0 if row is None else int(row["version"]),
                    metadata_table=metadata_table,
                )

    @staticmethod
    def column_names(connection: sqlite3.Connection, table: str) -> set[str]:
        """Return the column names of `table`.

        Args:
            connection: Open connection to the database.
            table: Name of an existing table.

        Returns:
            The table's column names.
        """
        return {row["name"] for row in connection.execute(f"PRAGMA table_info({table})")}

    @staticmethod
    def statements(script: str) -> tuple[str, ...]:
        """Split a `;`-separated SQL script into non-empty statements.

        Args:
            script: SQL statements separated by `;`.

        Returns:
            The stripped, non-empty statements in order.
        """
        return tuple(part.strip() for part in script.split(";") if part.strip())


class PostgresPool:
    """A lazily opened asyncpg pool with one-time schema setup.

    Attributes:
        dsn: asyncpg connection string.
        min_size: Minimum pooled connections.
        max_size: Maximum pooled connections.
        pool: The open asyncpg pool, or `None` before first use.
        open_lock: Serializes first-use pool creation and schema setup.
        SCHEMA_LOCK_KEY: Postgres advisory lock key held while any methodos
            schema is set up, so concurrent processes migrate one at a time.
    """

    SCHEMA_LOCK_KEY: ClassVar[int] = int.from_bytes(b"methodos", "big")

    def __init__(
        self,
        *,
        dsn: str,
        min_size: int = 1,
        max_size: int = 10,
        statements: Iterable[str] = (),
        migrations: MigrationRunner | None = None,
        metadata_table: str = "methodos_schema_meta",
    ) -> None:
        """Validate settings without opening a network connection.

        Args:
            dsn: asyncpg connection string; must not be blank.
            min_size: Minimum pooled connections (at least 1).
            max_size: Maximum pooled connections (at least `min_size`).
            statements: Idempotent schema statements run when the pool opens.
            migrations: Versioned migrations tracked in `metadata_table`.
            metadata_table: Single-row table holding the schema version.

        Raises:
            ValueError: If the DSN is blank or the pool sizes are inconsistent.
        """
        if not dsn.strip():
            raise ValueError("dsn must not be empty")
        if min_size < 1 or max_size < min_size:
            raise ValueError("pool sizes must satisfy 1 <= min_size <= max_size")
        self.dsn = dsn
        self.min_size = min_size
        self.max_size = max_size
        self.statements = tuple(statements)
        self.migrations = migrations
        self.metadata_table = metadata_table
        self.pool: Any | None = None
        self.open_lock = asyncio.Lock()

    async def open(self) -> Any:
        """Return the pool, creating it and applying the schema on first use.

        Concurrent first callers share one pool: creation is serialized, and
        the pool is published only after the schema setup has finished, so no
        caller can use it against a half-applied schema.

        Returns:
            The open asyncpg pool.

        Raises:
            RuntimeError: If asyncpg is not installed.
        """
        if self.pool is not None:
            return self.pool
        async with self.open_lock:
            if self.pool is None:
                self.pool = await self.create_pool()
        return self.pool

    async def create_pool(self) -> Any:
        """Create a new pool and apply the schema, terminating it on failure.

        Returns:
            The new pool with the schema applied.

        Raises:
            RuntimeError: If asyncpg is not installed.
        """
        asyncpg = ASYNCPG.load()
        pool = await asyncpg.create_pool(
            dsn=self.dsn, min_size=self.min_size, max_size=self.max_size
        )
        try:
            async with pool.acquire() as connection, connection.transaction():
                await self.apply_schema(connection)
        except BaseException:
            logger.exception("postgres_schema_setup_failed", min_size=self.min_size)
            pool.terminate()
            raise
        logger.info("postgres_pool_opened", min_size=self.min_size, max_size=self.max_size)
        return pool

    async def apply_schema(self, connection: Any) -> None:
        """Run the schema statements and pending migrations on `connection`.

        The caller owns the surrounding transaction. A transaction-scoped
        advisory lock serializes setup across processes, so the schema
        version is read only once every earlier setup has committed.

        Args:
            connection: An asyncpg connection inside an open transaction.

        Raises:
            MigrationError: If the stored schema version is unsupported.
        """
        await connection.execute("SELECT pg_advisory_xact_lock($1)", self.SCHEMA_LOCK_KEY)
        for statement in self.statements:
            await connection.execute(statement)
        if self.migrations is not None:
            version = await connection.fetchval(
                f"SELECT version FROM {self.metadata_table} LIMIT 1"
            )
            await self.migrations.apply_asyncpg(
                connection,
                0 if version is None else int(version),
                metadata_table=self.metadata_table,
            )

    async def close(self) -> None:
        """Close the pool if it is open."""
        if self.pool is not None:
            await self.pool.close()
            self.pool = None
            logger.info("postgres_pool_closed")

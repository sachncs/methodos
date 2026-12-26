"""Tests for `methodos.storage.backends`."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from methodos.migrations import Migration, MigrationRunner
from methodos.storage.backends import (
    ASYNCPG,
    SQLITE_VEC,
    OptionalDependency,
    PostgresPool,
    SqliteDatabase,
)


class CountingPoolFactory:
    """Wraps `asyncpg.create_pool` and counts the pools it creates."""

    def __init__(self, create_pool: Any) -> None:
        self.create_pool = create_pool
        self.calls = 0

    async def __call__(self, **kwargs: Any) -> Any:
        self.calls += 1
        return await self.create_pool(**kwargs)


class BarrierSchemaApplier:
    """Applies one schema from several threads released together."""

    def __init__(self, database: SqliteDatabase, threads: int) -> None:
        self.database = database
        self.barrier = threading.Barrier(threads)

    def __call__(self, index: int) -> int:
        del index
        self.barrier.wait()
        self.database.apply_schema(
            ["CREATE TABLE IF NOT EXISTS items (id TEXT PRIMARY KEY)"],
            added_columns={"items": {"label": "TEXT", "count": "INTEGER NOT NULL DEFAULT 0"}},
        )
        return 1


class TestOptionalDependency:
    def test_available_and_load(self) -> None:
        json_dependency = OptionalDependency(module="json", extra="none", purpose="JSON")
        assert json_dependency.available() is True
        assert json_dependency.load().__name__ == "json"

    def test_missing_module_explains_extra(self) -> None:
        missing = OptionalDependency(
            module="methodos_missing_module", extra="vec", purpose="vector search"
        )
        assert missing.available() is False
        with pytest.raises(RuntimeError, match=r"install methodos\[vec\] to enable vector search"):
            missing.load()

    def test_known_dependencies(self) -> None:
        assert (ASYNCPG.module, ASYNCPG.extra) == ("asyncpg", "postgres")
        assert (SQLITE_VEC.module, SQLITE_VEC.extra) == ("sqlite_vec", "vec")


class TestSqliteDatabase:
    def test_creates_parent_and_applies_pragmas(self, tmp_path: Path) -> None:
        database = SqliteDatabase(tmp_path / "nested" / "x.db", pragmas=("foreign_keys = ON",))
        assert database.path.parent.is_dir()
        with database.connect() as connection:
            assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert connection.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
            assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
            assert isinstance(connection.execute("SELECT 1 AS one").fetchone(), sqlite3.Row)

    def test_connect_closes_the_connection_when_the_block_exits(self, tmp_path: Path) -> None:
        database = SqliteDatabase(tmp_path / "x.db")
        with database.connect() as connection:
            connection.execute("SELECT 1")
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connection.execute("SELECT 1")

    def test_apply_schema_adds_missing_columns_once(self, tmp_path: Path) -> None:
        database = SqliteDatabase(tmp_path / "x.db")
        database.apply_schema(["CREATE TABLE IF NOT EXISTS items (id TEXT PRIMARY KEY)"])
        columns = {"items": {"label": "TEXT", "count": "INTEGER NOT NULL DEFAULT 0"}}
        database.apply_schema(
            ["CREATE TABLE IF NOT EXISTS items (id TEXT PRIMARY KEY)"], added_columns=columns
        )
        database.apply_schema(
            ["CREATE TABLE IF NOT EXISTS items (id TEXT PRIMARY KEY)"], added_columns=columns
        )
        with database.connect() as connection:
            assert SqliteDatabase.column_names(connection, "items") == {"id", "label", "count"}

    def test_apply_schema_runs_migrations(self, tmp_path: Path) -> None:
        database = SqliteDatabase(tmp_path / "x.db")
        runner = MigrationRunner(
            (Migration(version=1, statements=("CREATE TABLE notes (body TEXT)",)),)
        )
        statements = SqliteDatabase.statements(
            "CREATE TABLE IF NOT EXISTS schema_meta (version INTEGER NOT NULL);"
        )
        database.apply_schema(statements, migrations=runner)
        database.apply_schema(statements, migrations=runner)
        with database.connect() as connection:
            assert connection.execute("SELECT version FROM schema_meta").fetchone()[0] == 1
            assert SqliteDatabase.column_names(connection, "notes") == {"body"}

    def test_apply_schema_rolls_back_entirely_when_a_migration_fails(self, tmp_path: Path) -> None:
        database = SqliteDatabase(tmp_path / "x.db")
        runner = MigrationRunner(
            (Migration(version=1, statements=("CREATE TABLE notes (body TEXT)", "BROKEN SQL")),)
        )
        statements = ("CREATE TABLE IF NOT EXISTS schema_meta (version INTEGER NOT NULL)",)
        with pytest.raises(sqlite3.OperationalError, match="BROKEN"):
            database.apply_schema(statements, migrations=runner)
        with database.connect() as connection:
            tables = {
                row["name"]
                for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
        assert tables == set()

    def test_concurrent_apply_schema_adds_each_column_once(self, tmp_path: Path) -> None:
        database = SqliteDatabase(tmp_path / "x.db")
        database.apply_schema(["CREATE TABLE IF NOT EXISTS items (id TEXT PRIMARY KEY)"])
        threads = 8
        applier = BarrierSchemaApplier(database, threads)
        with ThreadPoolExecutor(max_workers=threads) as executor:
            assert sum(executor.map(applier, range(threads))) == threads
        with database.connect() as connection:
            assert SqliteDatabase.column_names(connection, "items") == {"id", "label", "count"}

    def test_transaction_commits_on_success(self, tmp_path: Path) -> None:
        database = SqliteDatabase(tmp_path / "x.db")
        database.apply_schema(["CREATE TABLE IF NOT EXISTS items (id TEXT PRIMARY KEY)"])
        with database.transaction() as connection:
            assert connection.in_transaction
            connection.execute("INSERT INTO items (id) VALUES ('kept')")
        with database.connect() as connection:
            assert [row["id"] for row in connection.execute("SELECT id FROM items")] == ["kept"]

    def test_transaction_rolls_back_when_the_block_raises(self, tmp_path: Path) -> None:
        database = SqliteDatabase(tmp_path / "x.db")
        database.apply_schema(["CREATE TABLE IF NOT EXISTS items (id TEXT PRIMARY KEY)"])
        with pytest.raises(LookupError, match="abort"), database.transaction() as connection:
            connection.execute("INSERT INTO items (id) VALUES ('discarded')")
            raise LookupError("abort")
        with database.connect() as connection:
            assert connection.execute("SELECT COUNT(*) FROM items").fetchone()[0] == 0

    def test_statements_split_script(self) -> None:
        assert SqliteDatabase.statements(" A ;\n; B;") == ("A", "B")

    def test_extension_is_loaded(self, tmp_path: Path) -> None:
        if not SQLITE_VEC.available():
            pytest.skip("sqlite-vec is not installed")
        database = SqliteDatabase(tmp_path / "x.db", extension=SQLITE_VEC)
        with database.connect() as connection:
            assert connection.execute("SELECT vec_version()").fetchone()[0]


class TestPostgresPool:
    @pytest.mark.parametrize(
        ("dsn", "min_size", "max_size", "message"),
        [
            (" ", 1, 1, "dsn"),
            ("postgresql://x", 0, 1, "pool sizes"),
            ("postgresql://x", 3, 2, "pool sizes"),
        ],
    )
    def test_validates_settings(self, dsn: str, min_size: int, max_size: int, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            PostgresPool(dsn=dsn, min_size=min_size, max_size=max_size)

    async def test_close_without_open_is_noop(self) -> None:
        pool = PostgresPool(dsn="postgresql://unused")
        await pool.close()
        assert pool.pool is None

    @pytest.mark.postgres
    async def test_open_applies_schema_and_migrations_once(self) -> None:
        dsn = os.environ.get("METHODOS_POSTGRES_TEST_DSN")
        if not dsn:
            pytest.skip("requires METHODOS_POSTGRES_TEST_DSN")
        runner = MigrationRunner(
            (
                Migration(
                    version=1,
                    statements=("CREATE TABLE IF NOT EXISTS pytest_backends_notes (body TEXT)",),
                ),
            )
        )
        pool = PostgresPool(
            dsn=dsn,
            statements=(
                "DROP TABLE IF EXISTS pytest_backends_meta",
                "DROP TABLE IF EXISTS pytest_backends_notes",
                "CREATE TABLE pytest_backends_meta (version INTEGER NOT NULL)",
            ),
            migrations=runner,
            metadata_table="pytest_backends_meta",
        )
        try:
            opened = await pool.open()
            assert await pool.open() is opened
            async with opened.acquire() as connection:
                assert await connection.fetchval("SELECT version FROM pytest_backends_meta") == 1
                await connection.execute("DROP TABLE pytest_backends_meta")
                await connection.execute("DROP TABLE pytest_backends_notes")
        finally:
            await pool.close()
        assert pool.pool is None

    @pytest.mark.postgres
    async def test_concurrent_open_creates_one_pool_after_schema_setup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dsn = os.environ.get("METHODOS_POSTGRES_TEST_DSN")
        if not dsn:
            pytest.skip("requires METHODOS_POSTGRES_TEST_DSN")
        asyncpg = ASYNCPG.load()
        factory = CountingPoolFactory(asyncpg.create_pool)
        monkeypatch.setattr(asyncpg, "create_pool", factory)
        pool = PostgresPool(dsn=dsn, statements=("SELECT pg_sleep(0.2)",))
        try:
            first = asyncio.create_task(pool.open())
            second = asyncio.create_task(pool.open())
            await asyncio.sleep(0.1)
            assert pool.pool is None
            opened = await asyncio.gather(first, second)
            assert opened[0] is opened[1] is pool.pool
            assert factory.calls == 1
        finally:
            await pool.close()

    @pytest.mark.postgres
    async def test_failed_setup_rolls_back_every_statement(self) -> None:
        dsn = os.environ.get("METHODOS_POSTGRES_TEST_DSN")
        if not dsn:
            pytest.skip("requires METHODOS_POSTGRES_TEST_DSN")
        cleanup = PostgresPool(dsn=dsn, statements=("DROP TABLE IF EXISTS pytest_backends_atomic",))
        try:
            await cleanup.open()
            failing = PostgresPool(
                dsn=dsn,
                statements=(
                    "CREATE TABLE pytest_backends_atomic (body TEXT)",
                    "SELECT * FROM pytest_no_such_table",
                ),
            )
            with pytest.raises(Exception, match="pytest_no_such_table"):
                await failing.open()
            opened = await cleanup.open()
            async with opened.acquire() as connection:
                assert (
                    await connection.fetchval("SELECT to_regclass('pytest_backends_atomic')")
                    is None
                )
        finally:
            await cleanup.close()

    @pytest.mark.postgres
    async def test_concurrent_setup_applies_migrations_once(self) -> None:
        dsn = os.environ.get("METHODOS_POSTGRES_TEST_DSN")
        if not dsn:
            pytest.skip("requires METHODOS_POSTGRES_TEST_DSN")
        cleanup = PostgresPool(
            dsn=dsn,
            statements=(
                "DROP TABLE IF EXISTS pytest_backends_race_meta",
                "DROP TABLE IF EXISTS pytest_backends_race_notes",
            ),
        )
        runner = MigrationRunner(
            (
                Migration(
                    version=1, statements=("CREATE TABLE pytest_backends_race_notes (b TEXT)",)
                ),
            )
        )
        pools = [
            PostgresPool(
                dsn=dsn,
                statements=(
                    "CREATE TABLE IF NOT EXISTS pytest_backends_race_meta (version INTEGER NOT NULL)",
                ),
                migrations=runner,
                metadata_table="pytest_backends_race_meta",
            )
            for _ in range(4)
        ]
        try:
            opened = await cleanup.open()
            await asyncio.gather(*(pool.open() for pool in pools))
            async with opened.acquire() as connection:
                assert await connection.fetch("SELECT version FROM pytest_backends_race_meta") == [
                    (1,)
                ]
                await connection.execute("DROP TABLE pytest_backends_race_meta")
                await connection.execute("DROP TABLE pytest_backends_race_notes")
        finally:
            await asyncio.gather(*(pool.close() for pool in (cleanup, *pools)))

    @pytest.mark.postgres
    async def test_failed_setup_closes_pool(self) -> None:
        dsn = os.environ.get("METHODOS_POSTGRES_TEST_DSN")
        if not dsn:
            pytest.skip("requires METHODOS_POSTGRES_TEST_DSN")
        pool = PostgresPool(dsn=dsn, statements=("SELECT * FROM pytest_no_such_table",))
        with pytest.raises(Exception, match="pytest_no_such_table"):
            await pool.open()
        assert pool.pool is None

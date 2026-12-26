"""Tests for `methodos.migrations`, the schema runner behind every backend."""

from __future__ import annotations

import sqlite3

import pytest

from methodos.migrations import Migration, MigrationError, MigrationRunner


class RecordingAsyncpgConnection:
    """Stand-in asyncpg connection that records executed statements."""

    def __init__(self) -> None:
        self.statements: list[tuple[str, tuple[object, ...]]] = []

    async def execute(self, statement: str, *args: object) -> None:
        self.statements.append((statement, args))


class TestMigrationRunner:
    def test_applies_ordered_sqlite_upgrades(self) -> None:
        runner = MigrationRunner(
            (
                Migration(1, ("CREATE TABLE data (value TEXT)",)),
                Migration(2, ("ALTER TABLE data ADD COLUMN revision INTEGER NOT NULL DEFAULT 0",)),
            )
        )
        with sqlite3.connect(":memory:") as connection:
            connection.execute("CREATE TABLE schema_meta (version INTEGER PRIMARY KEY)")
            runner.apply_sqlite(connection, 0)
            assert connection.execute("SELECT version FROM schema_meta").fetchone()[0] == 2
            columns = {row[1] for row in connection.execute("PRAGMA table_info(data)")}
            assert columns == {"value", "revision"}
        with sqlite3.connect(":memory:") as connection:
            connection.execute("CREATE TABLE schema_meta (version INTEGER PRIMARY KEY)")
            connection.execute("INSERT INTO schema_meta (version) VALUES (1)")
            connection.execute("CREATE TABLE data (value TEXT)")
            runner.apply_sqlite(connection, 1)
            assert "revision" in {row[1] for row in connection.execute("PRAGMA table_info(data)")}

    async def test_applies_asyncpg_statements(self) -> None:
        runner = MigrationRunner((Migration(1, ("CREATE TABLE data (value TEXT)",)),))
        connection = RecordingAsyncpgConnection()
        await runner.apply_asyncpg(connection, 0, metadata_table="methodos_schema_meta")
        assert connection.statements == [
            ("CREATE TABLE data (value TEXT)", ()),
            ("INSERT INTO methodos_schema_meta (version) VALUES ($1)", (1,)),
        ]
        upgrade_runner = MigrationRunner((Migration(1, ()), Migration(2, ())))
        await upgrade_runner.apply_asyncpg(connection, 1, metadata_table="methodos_schema_meta")
        assert connection.statements[-1] == (
            "UPDATE methodos_schema_meta SET version = $1",
            (2,),
        )

    def test_rejects_gaps_and_future_versions(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            MigrationRunner(())
        with pytest.raises(ValueError, match="contiguous"):
            MigrationRunner((Migration(2, ()),))
        runner = MigrationRunner((Migration(1, ()),))
        with pytest.raises(MigrationError, match="negative"):
            runner.pending(-1)
        with pytest.raises(MigrationError, match="unsupported"):
            runner.pending(2)

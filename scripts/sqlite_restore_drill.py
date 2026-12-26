"""Verify that a configured SQLite database can be backed up and reopened."""

from __future__ import annotations

import argparse
import asyncio
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from methodos.domain.schema import Node, ProceduralGraph
from methodos.storage import SQLiteRepository


@dataclass(frozen=True, slots=True, kw_only=True)
class SqliteRestoreDrill:
    """Back up a SQLite database, verify the copy, and reopen it.

    Attributes:
        source: SQLite database to back up.
        graph_id: Graph that must be readable from the reopened backup.
        seed: Whether to first write a minimal canary graph named `graph_id`.
    """

    source: Path
    graph_id: str | None = None
    seed: bool = False

    @classmethod
    def from_argv(cls, argv: Sequence[str] | None = None) -> SqliteRestoreDrill:
        """Build a drill from command-line arguments."""
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("source", type=Path, help="SQLite database to verify and reopen.")
        parser.add_argument(
            "--graph-id",
            help="Optional graph id that must be readable from the reopened backup.",
        )
        parser.add_argument(
            "--seed",
            action="store_true",
            help="Write a canary graph named --graph-id before running the drill.",
        )
        arguments = parser.parse_args(argv)
        if arguments.seed and not arguments.graph_id:
            parser.error("--seed requires --graph-id")
        return cls(source=arguments.source, graph_id=arguments.graph_id, seed=arguments.seed)

    async def seed_canary(self, source: Path) -> None:
        """Write a minimal terminal-only graph used as the recovery canary."""
        assert self.graph_id is not None
        canary = ProceduralGraph(
            id=self.graph_id, nodes={"start": Node(id="start")}, terminal_ids={"start"}
        )
        await SQLiteRepository(db_path=source).save_graph(canary)

    async def execute(self) -> None:
        """Create, verify, and reopen a temporary backup of `source`."""
        source = self.source.expanduser().resolve()
        if self.seed:
            await self.seed_canary(source)
        if not source.is_file():
            raise FileNotFoundError(f"SQLite source database not found: {source}")
        repository = SQLiteRepository(db_path=source)
        with tempfile.TemporaryDirectory(prefix="methodos-restore-drill-") as directory:
            backup = Path(directory) / "methodos-restore.db"
            await repository.backup_to(backup)
            await repository.verify_backup(backup)
            restored = SQLiteRepository(db_path=backup)
            if self.graph_id is not None:
                await restored.load_graph(self.graph_id)
        sys.stdout.write(f"restore drill passed: verified and reopened {source}\n")

    def run(self) -> int:
        """Run the drill and return a shell exit status."""
        asyncio.run(self.execute())
        return 0


if __name__ == "__main__":
    raise SystemExit(SqliteRestoreDrill.from_argv().run())

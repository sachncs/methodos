"""Typer CLI for `methodos`.

Subcommands:
- `init`: create a new empty graph (or import one from JSON)
- `inspect`: print a graph summary
- `serve`: start the FastAPI service via uvicorn
- `replay`: print trajectories from the trajectory log
- `backup`, `verify-backup`, `restore-backup`: SQLite backup lifecycle
- `evolve`: validate task files and hand off to the Python SDK
- `eval`: run a paper benchmark (only `hotpotqa` is shipped; gated by
  the `[eval]` extra)

`MethodosCli` registers its bound methods as Typer commands; the console
script `methodos` runs `methodos.cli:cli`. Async work runs through
`MethodosCli.execute`, which turns expected failures (missing graphs,
unreadable or invalid files, bad settings, corrupt backups) into a one-line
`error: ...` on standard error and exit code 1. Logging is configured once in
the root callback.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Coroutine
from pathlib import Path
from typing import Annotated, ClassVar

import structlog
import typer
import uvicorn

from methodos.domain.schema import ProceduralGraph
from methodos.logs import LoggingConfigurator
from methodos.storage import (
    BackupStore,
    CorruptRecordError,
    GraphAlreadyExistsError,
    Repository,
    StorageSettings,
    Task,
)

__all__ = ["MethodosCli", "cli"]

logger = structlog.get_logger(__name__)


class MethodosCli:
    """The `methodos` command-line application.

    Attributes:
        typer: The Typer application with every command registered.
        EXPECTED_ERRORS: Failures caused by input or environment, reported as
            one line instead of a traceback. `ValueError` covers malformed
            JSON, graph validation and settings errors; `OSError` covers
            missing or existing files.
    """

    EXPECTED_ERRORS: ClassVar[tuple[type[Exception], ...]] = (
        OSError,
        ValueError,
        sqlite3.DatabaseError,
        CorruptRecordError,
    )

    def __init__(self) -> None:
        """Create the Typer application and register the commands."""
        self.typer = typer.Typer(
            name="methodos",
            help="Self-evolving procedural graph adapter for LLM agents.",
            no_args_is_help=True,
        )
        self.typer.callback()(self.main)
        self.typer.command()(self.init)
        self.typer.command()(self.inspect)
        self.typer.command()(self.serve)
        self.typer.command()(self.replay)
        self.typer.command()(self.backup)
        self.typer.command("verify-backup")(self.verify_backup)
        self.typer.command("restore-backup")(self.restore_backup)
        self.typer.command()(self.evolve)
        self.typer.command()(self.eval)

    @classmethod
    def execute[T](cls, work: Coroutine[object, object, T]) -> T:
        """Run `work`, reporting expected failures without a traceback.

        Args:
            work: The command's coroutine.

        Returns:
            The coroutine's result.

        Raises:
            typer.Exit: With code 1 after printing `error: <message>` to
                standard error, when `work` raises one of `EXPECTED_ERRORS`.
        """
        try:
            return asyncio.run(work)
        except cls.EXPECTED_ERRORS as exc:
            logger.debug("cli_command_failed", error_type=type(exc).__name__)
            message = " ".join(str(exc).split()) or type(exc).__name__
            typer.echo(f"error: {message}", err=True)
            raise typer.Exit(code=1) from exc

    @staticmethod
    def repository() -> Repository:
        """Return the repository configured by the environment.

        Returns:
            The repository from `StorageSettings.from_env().open()`.
        """
        return StorageSettings.from_env().open()

    @classmethod
    def backup_store(cls, unsupported_message: str) -> BackupStore:
        """Return the configured repository as a backup store.

        Args:
            unsupported_message: Error printed when the backend has no backups.

        Returns:
            The backup-capable repository.

        Raises:
            typer.Exit: With code 2 when the backend cannot back up.
        """
        repo = cls.repository()
        if not isinstance(repo, BackupStore):
            typer.echo(unsupported_message, err=True)
            raise typer.Exit(code=2)
        return repo

    def main(
        self,
        verbose: Annotated[
            bool,
            typer.Option("--verbose", "-v", help="Enable debug logging."),
        ] = False,
    ) -> None:
        """Methodos — queryable know-how for LLM agents."""
        LoggingConfigurator.from_env(verbose=verbose).configure()

    def init(
        self,
        graph_id: Annotated[str, typer.Option(help="Graph identifier to create.")] = "default",
        from_path: Annotated[
            Path | None,
            typer.Option(help="Import from existing graph JSON."),
        ] = None,
        force: Annotated[
            bool,
            typer.Option("--force", help="Replace a graph that already exists."),
        ] = False,
    ) -> None:
        """Create a new empty graph (or import one from JSON)."""
        try:
            self.execute(self.create_graph(graph_id, from_path, force=force))
        except GraphAlreadyExistsError as exc:
            typer.echo(f"graph {graph_id!r} already exists; pass --force to replace it", err=True)
            raise typer.Exit(code=1) from exc

    async def create_graph(
        self, graph_id: str, from_path: Path | None, *, force: bool = False
    ) -> ProceduralGraph:
        """Create a new or imported graph under `graph_id`.

        Args:
            graph_id: Identifier of the created graph.
            from_path: Optional graph JSON to import.
            force: Replace a stored graph with the same id instead of failing.

        Returns:
            The stored graph.

        Raises:
            GraphAlreadyExistsError: When `graph_id` exists and `force` is off.
        """
        repo = self.repository()
        if from_path is not None:
            data = json.loads(from_path.read_text())
            graph = ProceduralGraph.model_validate(data).model_copy(update={"id": graph_id})
        else:
            graph = ProceduralGraph(id=graph_id)
        if force:
            await repo.save_graph(graph)
        else:
            await repo.create_graph(graph)
        logger.debug("cli_graph_created", graph_id=graph_id, imported=from_path is not None)
        typer.echo(f"created graph {graph_id!r}")
        return graph

    def inspect(
        self,
        graph_id: Annotated[str, typer.Option(help="Graph identifier to inspect.")] = "default",
    ) -> None:
        """Print a graph summary."""
        self.execute(self.print_summary(graph_id))

    async def print_summary(self, graph_id: str) -> None:
        """Print the summary of graph `graph_id`.

        Args:
            graph_id: Identifier of the graph.
        """
        graph = await self.repository().load_graph(graph_id)
        typer.echo(f"Graph {graph.id!r}:")
        typer.echo(f"  schema_version: {graph.schema_version}")
        typer.echo(f"  nodes: {len(graph.nodes)}")
        typer.echo(f"  edges: {len(graph.edges)}")
        typer.echo(f"  terminals: {len(graph.terminal_ids)}")
        typer.echo(f"  metadata: {graph.metadata}")

    def serve(
        self,
        host: Annotated[str, typer.Option()] = "127.0.0.1",
        port: Annotated[int, typer.Option()] = 8000,
        reload: Annotated[bool, typer.Option()] = False,
    ) -> None:
        """Start the FastAPI service via uvicorn."""
        logger.debug("cli_serve_started", host=host, port=port, reload=reload)
        uvicorn.run("methodos.service.asgi:app", host=host, port=port, reload=reload)

    def replay(
        self,
        graph_id: Annotated[
            str, typer.Option(help="Graph identifier whose trajectories to replay.")
        ] = "default",
        split: Annotated[str, typer.Option(help="Trajectory split (train/val/test).")] = "train",
        limit: Annotated[int, typer.Option(min=1, help="Maximum trajectories to print.")] = 10,
    ) -> None:
        """Print recent trajectories from the trajectory log."""
        self.execute(self.print_trajectories(graph_id, split, limit))

    async def print_trajectories(self, graph_id: str, split: str, limit: int) -> None:
        """Print up to `limit` trajectories of `graph_id` in `split`.

        Args:
            graph_id: Identifier of the graph.
            split: Trajectory split.
            limit: Maximum trajectories to print.
        """
        count = 0
        async for trajectory in self.repository().read_trajectories(graph_id, split):
            if count >= limit:
                break
            typer.echo(
                f"task: {trajectory.task.query!r} score={trajectory.score:.2f} "
                f"steps={len(trajectory.steps)}"
            )
            count += 1
        if count == 0:
            typer.echo(f"(no trajectories for graph {graph_id!r} split={split!r})")

    def backup(
        self,
        destination: Annotated[Path, typer.Argument(help="Destination SQLite backup path.")],
    ) -> None:
        """Create an integrity-checked backup of the configured SQLite database."""
        self.execute(self.create_backup(destination))

    async def create_backup(self, destination: Path) -> None:
        """Back up the configured database to `destination`.

        Args:
            destination: Backup file to create.
        """
        store = self.backup_store("The configured backend does not support local backups.")
        await store.backup_to(destination)
        typer.echo(f"created verified backup at {destination}")

    def verify_backup(
        self,
        source: Annotated[Path, typer.Argument(help="SQLite backup path to verify.")],
    ) -> None:
        """Verify a SQLite backup's integrity and schema before restore."""
        self.execute(self.check_backup(source))

    async def check_backup(self, source: Path) -> None:
        """Verify the backup at `source`.

        Args:
            source: Backup file to verify.
        """
        store = self.backup_store("The configured backend does not support local backups.")
        await store.verify_backup(source)
        typer.echo(f"verified backup at {source}")

    def restore_backup(
        self,
        source: Annotated[Path, typer.Argument(help="Verified SQLite backup path.")],
        destination: Annotated[Path, typer.Argument(help="New SQLite database path to create.")],
    ) -> None:
        """Restore a verified SQLite backup without overwriting a destination."""
        self.execute(self.restore(source, destination))

    async def restore(self, source: Path, destination: Path) -> None:
        """Restore the backup at `source` into a new database at `destination`.

        Args:
            source: Verified backup file.
            destination: Database file to create.
        """
        store = self.backup_store("The configured backend does not support local restores.")
        await store.restore_backup_to(source, destination)
        typer.echo(f"restored verified backup to {destination}")

    def evolve(
        self,
        graph_id: Annotated[str, typer.Option(help="Graph identifier to evolve.")] = "default",
        k_rounds: Annotated[int, typer.Option(min=1, max=100, help="Evolution rounds.")] = 10,
        train_path: Annotated[
            Path | None,
            typer.Option(help="JSONL of {query, expected} for train tasks."),
        ] = None,
        val_path: Annotated[
            Path | None,
            typer.Option(help="JSONL of {query, expected} for val tasks."),
        ] = None,
        model: Annotated[
            str, typer.Option(help="LLM model identifier for refiner + scoring.")
        ] = "gpt-4o-mini",
    ) -> None:
        """Run K rounds of self-evolution on the graph (thin wrapper).

        For full evolution runs use the Python SDK directly; this command
        exists for the common case of inspecting graph state after evolution.
        """
        if train_path is None or val_path is None:
            typer.echo(
                "Both --train-path and --val-path are required. "
                "For full evolution use methodos.evolution.EvolutionEngine "
                "directly in Python.",
                err=True,
            )
            raise typer.Exit(code=2)
        try:
            train_tasks = self.load_tasks(train_path)
            val_tasks = self.load_tasks(val_path)
        except ValueError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(code=2) from exc
        if not train_tasks or not val_tasks:
            typer.echo(
                "Both task files must contain at least one non-empty JSONL record.", err=True
            )
            raise typer.Exit(code=2)
        self.execute(
            self.describe_evolution(
                graph_id,
                k_rounds=k_rounds,
                train_tasks=train_tasks,
                val_tasks=val_tasks,
                model=model,
            )
        )

    @staticmethod
    def load_tasks(path: Path) -> list[Task]:
        """Load non-empty JSONL task records with actionable errors.

        Args:
            path: JSONL file of `{query, expected}` records.

        Returns:
            The tasks, in file order.

        Raises:
            ValueError: When the file cannot be read or a record is invalid.
        """
        tasks: list[Task] = []
        try:
            lines = path.read_text().splitlines()
        except OSError as exc:
            raise ValueError(f"cannot read task file {path}: {exc}") from exc
        for line_number, line in enumerate(lines, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON in {path} at line {line_number}") from exc
            if not isinstance(record, dict) or not isinstance(record.get("query"), str):
                raise ValueError(
                    f"task record in {path} at line {line_number} must contain a string query"
                )
            tasks.append(Task(query=record["query"], expected=record.get("expected")))
        return tasks

    async def describe_evolution(
        self,
        graph_id: str,
        *,
        k_rounds: int,
        train_tasks: list[Task],
        val_tasks: list[Task],
        model: str,
    ) -> None:
        """Load the graph and print the SDK handoff for an evolution run.

        Args:
            graph_id: Identifier of the graph.
            k_rounds: Requested evolution rounds.
            train_tasks: Loaded training tasks.
            val_tasks: Loaded validation tasks.
            model: Requested model identifier.
        """
        graph = await self.repository().load_graph(graph_id)
        typer.echo(
            f"graph loaded: {len(graph.nodes)} nodes, "
            f"{len(graph.edges)} edges; loaded {len(train_tasks)} train and "
            f"{len(val_tasks)} validation tasks for {k_rounds} rounds with {model!r}. "
            "Use the Python SDK for real "
            f"evolution; this command demonstrates the wiring."
        )

    def eval(
        self,
        benchmark: Annotated[
            str, typer.Option(help="Benchmark name (currently: hotpotqa).")
        ] = "hotpotqa",
        graph_id: Annotated[
            str | None,
            typer.Option(help="Optional graph to use during eval."),
        ] = None,
        n: Annotated[int, typer.Option(min=1, max=10_000, help="Number of examples.")] = 200,
        seed: Annotated[int, typer.Option()] = 0,
        model: Annotated[str, typer.Option(help="LLM model for the eval solver.")] = "gpt-4o-mini",
    ) -> None:
        """Run methodos against a paper benchmark."""
        if benchmark != "hotpotqa":
            typer.echo(f"unknown benchmark: {benchmark!r}", err=True)
            raise typer.Exit(code=1)
        try:
            from eval.hotpotqa.run import HotpotQAEvaluation
        except ModuleNotFoundError as exc:
            typer.echo(
                "The eval command requires the optional dependencies; install methodos[eval].",
                err=True,
            )
            raise typer.Exit(code=2) from exc
        logger.debug("cli_eval_started", benchmark=benchmark, graph_id=graph_id, n=n, seed=seed)
        evaluation = HotpotQAEvaluation(graph_id=graph_id, n=n, seed=seed, model=model)
        self.execute(evaluation.execute())


cli = MethodosCli().typer


if __name__ == "__main__":
    cli()

"""Tests for `methodos.cli` (Typer subcommands)."""

from __future__ import annotations

import asyncio
import builtins
import json
import os
import sys
import types
from pathlib import Path
from typing import ClassVar

import pytest
import uvicorn
from typer.testing import CliRunner

from methodos.cli import cli
from methodos.domain.schema import Node, ProceduralGraph
from methodos.storage import (
    FilesystemRepository,
    SQLiteRepository,
    Task,
    Trajectory,
)
from tests.support.base import MethodosTestCase


class RecordingEvaluation:
    """Stand-in for `HotpotQAEvaluation` that records its configuration."""

    calls: ClassVar[list[dict[str, object]]] = []

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs

    async def execute(self) -> None:
        RecordingEvaluation.calls.append(self.kwargs)


class RecordingServer:
    """Stand-in for `uvicorn.run` that records its arguments."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def __call__(self, *args: object, **kwargs: object) -> None:
        self.calls.append((args, kwargs))


class CliTestCase(MethodosTestCase):
    """Base class providing the CLI runner and seeded repositories."""

    @pytest.fixture
    def runner(self) -> CliRunner:
        """Typer's CliRunner for invoking subcommands."""
        return CliRunner()

    @pytest.fixture
    def seeded_filesystem_repo(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> FilesystemRepository:
        """Filesystem repo seeded with one graph; PGRAPH_HOME set."""
        monkeypatch.setenv("PGRAPH_HOME", str(tmp_path / "home"))
        repo = FilesystemRepository(root=tmp_path / "home")
        graph = ProceduralGraph(
            id="g",
            nodes={"start": Node(id="start"), "answer": Node(id="answer")},
            terminal_ids={"answer"},
        )
        asyncio.run(repo.save_graph(graph))
        # Also append one trajectory for replay tests
        asyncio.run(
            repo.append_trajectory(
                "g",
                "train",
                Trajectory(task=Task(query="tq"), steps=(("a", "b"),), score=0.7),
            )
        )
        return repo

    @pytest.fixture
    def seeded_sqlite_repo(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> SQLiteRepository:
        """SQLite repo seeded; PGRAPH_HOME set to override default location."""
        monkeypatch.setenv("PGRAPH_HOME", str(tmp_path / "home"))
        monkeypatch.setenv("PGRAPH_BACKEND", "sqlite")
        repo = SQLiteRepository(db_path=tmp_path / "home" / "test.db")
        graph = ProceduralGraph(
            id="g",
            nodes={"start": Node(id="start"), "answer": Node(id="answer")},
            terminal_ids={"answer"},
        )
        asyncio.run(repo.save_graph(graph))
        return repo


# ----------------------------------------------------------------------------
# init
# ----------------------------------------------------------------------------


class TestInitCommand(CliTestCase):
    def test_creates_empty_graph(
        self,
        runner: CliRunner,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setenv("PGRAPH_HOME", str(tmp_path))
        result = runner.invoke(
            cli,
            ["init", "--graph-id", "new"],
            env={"PGRAPH_HOME": str(tmp_path), "PGRAPH_BACKEND": "filesystem"},
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert "created graph 'new'" in result.stdout

    def test_imports_from_json(
        self,
        runner: CliRunner,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setenv("PGRAPH_HOME", str(tmp_path))
        graph_path = tmp_path / "input.json"
        graph_path.write_text(
            json.dumps(
                ProceduralGraph(
                    id="x",
                    nodes={"a": Node(id="a")},
                    terminal_ids={"a"},
                ).model_dump(mode="json")
            )
        )
        result = runner.invoke(
            cli,
            ["init", "--graph-id", "y", "--from-path", str(graph_path)],
            env={"PGRAPH_HOME": str(tmp_path), "PGRAPH_BACKEND": "filesystem"},
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert "created graph 'y'" in result.stdout

    def test_refuses_to_replace_existing_graph(
        self,
        runner: CliRunner,
        seeded_filesystem_repo: FilesystemRepository,
    ) -> None:
        environment = {"PGRAPH_HOME": os.environ["PGRAPH_HOME"], "PGRAPH_BACKEND": "filesystem"}
        result = runner.invoke(cli, ["init", "--graph-id", "g"], env=environment)
        assert result.exit_code == 1
        assert "graph 'g' already exists; pass --force to replace it" in result.stderr
        assert len(asyncio.run(seeded_filesystem_repo.load_graph("g")).nodes) == 2

    def test_force_replaces_existing_graph(
        self,
        runner: CliRunner,
        seeded_filesystem_repo: FilesystemRepository,
    ) -> None:
        environment = {"PGRAPH_HOME": os.environ["PGRAPH_HOME"], "PGRAPH_BACKEND": "filesystem"}
        result = runner.invoke(
            cli, ["init", "--graph-id", "g", "--force"], env=environment, catch_exceptions=False
        )
        assert result.exit_code == 0
        assert "created graph 'g'" in result.stdout
        assert asyncio.run(seeded_filesystem_repo.load_graph("g")).nodes == {}

    def test_missing_from_path_fails(
        self,
        runner: CliRunner,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setenv("PGRAPH_HOME", str(tmp_path))
        result = runner.invoke(
            cli,
            ["init", "--graph-id", "x", "--from-path", str(tmp_path / "nope.json")],
            env={"PGRAPH_HOME": str(tmp_path), "PGRAPH_BACKEND": "filesystem"},
        )
        assert result.exit_code != 0


# ----------------------------------------------------------------------------
# inspect
# ----------------------------------------------------------------------------


class TestInspectCommand(CliTestCase):
    def test_prints_summary(
        self,
        runner: CliRunner,
        seeded_filesystem_repo: FilesystemRepository,
    ) -> None:
        result = runner.invoke(
            cli,
            ["inspect", "--graph-id", "g"],
            env={"PGRAPH_HOME": os.environ["PGRAPH_HOME"], "PGRAPH_BACKEND": "filesystem"},
            catch_exceptions=False,
        )
        assert result.exit_code == 0, (result.exit_code, result.stdout)
        assert "Graph 'g'" in result.stdout
        assert "nodes: 2" in result.stdout
        assert "edges: 0" in result.stdout

    def test_missing_graph_exits_nonzero(
        self,
        runner: CliRunner,
        seeded_filesystem_repo: FilesystemRepository,
    ) -> None:
        result = runner.invoke(
            cli,
            ["inspect", "--graph-id", "nope"],
            env={"PGRAPH_HOME": os.environ["PGRAPH_HOME"], "PGRAPH_BACKEND": "filesystem"},
        )
        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)
        assert result.stderr.startswith("error: graph 'nope' not found")
        assert len(result.stderr.strip().splitlines()) == 1


class TestExpectedErrors(CliTestCase):
    @pytest.mark.parametrize(
        ("content", "message"),
        [
            ("{not json", "error: Expecting property name"),
            ('{"nodes": 3}', "error: 2 validation errors for ProceduralGraph id Field required"),
        ],
    )
    def test_invalid_import_file_prints_one_line(
        self, runner: CliRunner, tmp_path: Path, content: str, message: str
    ) -> None:
        source = tmp_path / "graph.json"
        source.write_text(content)
        result = runner.invoke(
            cli,
            ["init", "--graph-id", "x", "--from-path", str(source)],
            env={"PGRAPH_HOME": str(tmp_path), "PGRAPH_BACKEND": "filesystem"},
        )
        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)
        assert result.stderr.startswith(message)
        assert "Traceback" not in result.output

    def test_corrupt_backup_prints_one_line(self, runner: CliRunner, tmp_path: Path) -> None:
        corrupt = tmp_path / "corrupt.db"
        corrupt.write_bytes(b"not a database")
        result = runner.invoke(
            cli,
            ["verify-backup", str(corrupt)],
            env={"PGRAPH_HOME": str(tmp_path), "PGRAPH_BACKEND": "sqlite"},
        )
        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)
        assert result.stderr.startswith("error: ")
        assert len(result.stderr.strip().splitlines()) == 1

    def test_invalid_storage_settings_print_one_line(
        self, runner: CliRunner, tmp_path: Path
    ) -> None:
        result = runner.invoke(
            cli,
            ["inspect", "--graph-id", "x"],
            env={"PGRAPH_HOME": str(tmp_path), "PGRAPH_BACKEND": "nosuch"},
        )
        assert result.exit_code == 1
        assert result.stderr.startswith("error: ")
        assert "PGRAPH_BACKEND" in result.stderr


# ----------------------------------------------------------------------------
# replay
# ----------------------------------------------------------------------------


class TestReplayCommand(CliTestCase):
    def test_prints_trajectories(
        self,
        runner: CliRunner,
        seeded_filesystem_repo: FilesystemRepository,
    ) -> None:
        result = runner.invoke(
            cli,
            ["replay", "--graph-id", "g"],
            env={"PGRAPH_HOME": os.environ["PGRAPH_HOME"], "PGRAPH_BACKEND": "filesystem"},
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert "tq" in result.stdout

    def test_no_trajectories_prints_marker(
        self,
        runner: CliRunner,
        seeded_filesystem_repo: FilesystemRepository,
    ) -> None:
        result = runner.invoke(
            cli,
            ["replay", "--graph-id", "g", "--split", "val"],
            env={"PGRAPH_HOME": os.environ["PGRAPH_HOME"], "PGRAPH_BACKEND": "filesystem"},
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert "no trajectories" in result.stdout

    def test_limit_stops_after_requested_trajectories(
        self,
        runner: CliRunner,
        seeded_filesystem_repo: FilesystemRepository,
    ) -> None:
        asyncio.run(
            seeded_filesystem_repo.append_trajectory(
                "g", "train", Trajectory(task=Task(query="second"), steps=(), score=0.1)
            )
        )
        result = runner.invoke(
            cli,
            ["replay", "--graph-id", "g", "--limit", "1"],
            env={"PGRAPH_HOME": os.environ["PGRAPH_HOME"], "PGRAPH_BACKEND": "filesystem"},
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert "tq" in result.stdout
        assert "second" not in result.stdout


class TestServeCommand(CliTestCase):
    def test_runs_the_service_app(self, runner: CliRunner, monkeypatch: pytest.MonkeyPatch) -> None:
        recorder = RecordingServer()
        monkeypatch.setattr(uvicorn, "run", recorder)
        result = runner.invoke(cli, ["serve", "--port", "9000"], catch_exceptions=False)
        assert result.exit_code == 0
        assert recorder.calls == [
            (("methodos.service.asgi:app",), {"host": "127.0.0.1", "port": 9000, "reload": False})
        ]


class TestBackupCommand(CliTestCase):
    def test_creates_verified_backup(
        self,
        runner: CliRunner,
        seeded_sqlite_repo: SQLiteRepository,
        tmp_path: Path,
    ) -> None:
        destination = tmp_path / "backup" / "methodos.db"
        result = runner.invoke(
            cli,
            ["backup", str(destination)],
            env={"PGRAPH_HOME": os.environ["PGRAPH_HOME"], "PGRAPH_BACKEND": "sqlite"},
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert destination.exists()
        assert "created verified backup" in result.stdout

    def test_rejects_non_sqlite_backend(
        self,
        runner: CliRunner,
        seeded_filesystem_repo: FilesystemRepository,
        tmp_path: Path,
    ) -> None:
        result = runner.invoke(
            cli,
            ["backup", str(tmp_path / "backup.db")],
            env={"PGRAPH_HOME": os.environ["PGRAPH_HOME"], "PGRAPH_BACKEND": "filesystem"},
        )
        assert result.exit_code == 2
        assert "does not support local backups" in (result.stdout or "") + (result.stderr or "")

    def test_verifies_existing_backup(
        self,
        runner: CliRunner,
        seeded_sqlite_repo: SQLiteRepository,
        tmp_path: Path,
    ) -> None:
        destination = tmp_path / "backup.db"
        asyncio.run(seeded_sqlite_repo.backup_to(destination))
        result = runner.invoke(
            cli,
            ["verify-backup", str(destination)],
            env={"PGRAPH_HOME": os.environ["PGRAPH_HOME"], "PGRAPH_BACKEND": "sqlite"},
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert "verified backup" in result.stdout

    def test_verify_rejects_non_sqlite_backend(
        self,
        runner: CliRunner,
        seeded_filesystem_repo: FilesystemRepository,
        tmp_path: Path,
    ) -> None:
        result = runner.invoke(
            cli,
            ["verify-backup", str(tmp_path / "backup.db")],
            env={"PGRAPH_HOME": os.environ["PGRAPH_HOME"], "PGRAPH_BACKEND": "filesystem"},
        )
        assert result.exit_code == 2
        assert "does not support local backups" in (result.stdout or "") + (result.stderr or "")

    def test_restores_backup_without_overwriting(
        self,
        runner: CliRunner,
        seeded_sqlite_repo: SQLiteRepository,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "backup.db"
        destination = tmp_path / "restored.db"
        asyncio.run(seeded_sqlite_repo.backup_to(source))

        result = runner.invoke(
            cli,
            ["restore-backup", str(source), str(destination)],
            env={"PGRAPH_HOME": os.environ["PGRAPH_HOME"], "PGRAPH_BACKEND": "sqlite"},
            catch_exceptions=False,
        )

        assert result.exit_code == 0
        assert destination.exists()
        assert "restored verified backup" in result.stdout

    def test_restore_rejects_non_sqlite_backend(
        self,
        runner: CliRunner,
        seeded_filesystem_repo: FilesystemRepository,
        tmp_path: Path,
    ) -> None:
        result = runner.invoke(
            cli,
            ["restore-backup", str(tmp_path / "backup.db"), str(tmp_path / "restored.db")],
            env={"PGRAPH_HOME": os.environ["PGRAPH_HOME"], "PGRAPH_BACKEND": "filesystem"},
        )
        assert result.exit_code == 2
        assert "does not support local restores" in (result.stdout or "") + (result.stderr or "")


# ----------------------------------------------------------------------------
# eval
# ----------------------------------------------------------------------------


class TestEvalCommand(CliTestCase):
    def test_unknown_benchmark_fails(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["eval", "--benchmark", "bogus"])
        assert result.exit_code == 1
        # typer echoes via stderr for error paths
        combined = (result.stdout or "") + (result.stderr or "")
        assert "unknown benchmark" in combined

    def test_hotpotqa_dispatches_to_optional_runner(
        self,
        runner: CliRunner,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake_module = types.ModuleType("eval.hotpotqa.run")
        fake_module.HotpotQAEvaluation = RecordingEvaluation  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "eval.hotpotqa.run", fake_module)
        RecordingEvaluation.calls.clear()
        result = runner.invoke(cli, ["eval", "--benchmark", "hotpotqa", "--n", "1"])
        assert result.exit_code == 0, (result.exit_code, result.stdout)
        assert RecordingEvaluation.calls == [
            {"graph_id": None, "n": 1, "seed": 0, "model": "gpt-4o-mini"}
        ]

    def test_hotpotqa_requires_the_eval_extra(
        self,
        runner: CliRunner,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setitem(sys.modules, "eval.hotpotqa.run", None)
        result = runner.invoke(cli, ["eval", "--benchmark", "hotpotqa"])
        assert result.exit_code == 2
        assert "install methodos[eval]" in (result.stdout or "") + (result.stderr or "")


# ----------------------------------------------------------------------------
# evolve
# ----------------------------------------------------------------------------


class TestEvolveCommand(CliTestCase):
    def test_missing_paths_fails(
        self,
        runner: CliRunner,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setenv("PGRAPH_HOME", str(tmp_path))
        # Typer rejects missing required options with exit code 2.
        result = runner.invoke(
            cli,
            ["evolve", "--graph-id", "x"],
            env={"PGRAPH_HOME": str(tmp_path), "PGRAPH_BACKEND": "filesystem"},
        )
        assert result.exit_code != 0

    def test_loads_tasks(
        self,
        runner: CliRunner,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setenv("PGRAPH_HOME", str(tmp_path))
        repo = FilesystemRepository(root=tmp_path)
        asyncio.run(
            repo.save_graph(
                ProceduralGraph(
                    id="x",
                    nodes={"start": Node(id="start"), "answer": Node(id="answer")},
                    terminal_ids={"answer"},
                )
            )
        )
        train = tmp_path / "train.jsonl"
        train.write_text(json.dumps({"query": "q1"}) + "\n")
        val = tmp_path / "val.jsonl"
        val.write_text(json.dumps({"query": "v1"}) + "\n")
        result = runner.invoke(
            cli,
            [
                "evolve",
                "--graph-id",
                "x",
                "--train-path",
                str(train),
                "--val-path",
                str(val),
            ],
            env={"PGRAPH_HOME": str(tmp_path), "PGRAPH_BACKEND": "filesystem"},
            catch_exceptions=False,
        )
        # Command validates and loads tasks, then prints the SDK handoff.
        assert result.exit_code == 0
        assert "loaded 1 train and 1 validation tasks" in result.stdout
        assert "Python SDK" in result.stdout

    @pytest.mark.parametrize(
        ("train_content", "val_content", "expected"),
        [
            ("{not-json}\n", '{"query": "v1"}\n', "invalid JSON"),
            ('{"query": 42}\n', '{"query": "v1"}\n', "string query"),
            ("\n", '{"query": "v1"}\n', "at least one"),
        ],
    )
    def test_rejects_invalid_or_empty_task_files(
        self,
        runner: CliRunner,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        train_content: str,
        val_content: str,
        expected: str,
    ) -> None:
        monkeypatch.setenv("PGRAPH_HOME", str(tmp_path))
        train = tmp_path / "train.jsonl"
        train.write_text(train_content)
        val = tmp_path / "val.jsonl"
        val.write_text(val_content)
        result = runner.invoke(
            cli,
            [
                "evolve",
                "--graph-id",
                "missing",
                "--train-path",
                str(train),
                "--val-path",
                str(val),
            ],
            env={"PGRAPH_HOME": str(tmp_path), "PGRAPH_BACKEND": "filesystem"},
        )
        assert result.exit_code == 2
        assert expected in (result.stdout or "") + (result.stderr or "")

    # ----------------------------------------------------------------------------
    # help and root callback
    # ----------------------------------------------------------------------------

    def test_rejects_unreadable_task_file(
        self,
        runner: CliRunner,
        tmp_path: Path,
    ) -> None:
        val = tmp_path / "val.jsonl"
        val.write_text('{"query": "v1"}\n')
        result = runner.invoke(
            cli,
            [
                "evolve",
                "--train-path",
                str(tmp_path / "missing.jsonl"),
                "--val-path",
                str(val),
            ],
            env={"PGRAPH_HOME": str(tmp_path), "PGRAPH_BACKEND": "filesystem"},
        )
        assert result.exit_code == 2
        assert "cannot read task file" in (result.stdout or "") + (result.stderr or "")


class TestRootCallback(CliTestCase):
    def test_help_exits_zero(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "methodos" in result.stdout

    def test_no_args_exits_nonzero_but_shows_usage(
        self,
        runner: CliRunner,
    ) -> None:
        # Typer's `no_args_is_help=True` triggers a SystemExit(2) when no
        # args are provided; the usage is still printed to stdout.
        result = runner.invoke(cli, [])
        assert result.exit_code != 0
        assert "Usage:" in result.stdout or "methodos" in result.stdout

    def test_verbose_flag_accepted(
        self,
        runner: CliRunner,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setenv("PGRAPH_HOME", str(tmp_path))
        result = runner.invoke(
            cli,
            ["-v", "init", "--graph-id", "v"],
            env={"PGRAPH_HOME": str(tmp_path), "PGRAPH_BACKEND": "filesystem"},
            catch_exceptions=False,
        )
        assert result.exit_code == 0

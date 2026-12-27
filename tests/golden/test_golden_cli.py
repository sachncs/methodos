"""Golden snapshots of CLI help text and command output."""

from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar
from unittest import mock

import pytest
import typer.rich_utils
from syrupy.assertion import SnapshotAssertion
from typer.testing import CliRunner

from methodos.cli import cli
from tests.golden.normalizer import GoldenNormalizer
from tests.support.base import MethodosTestCase


class GoldenCliRunner:
    """Runs CLI commands in a fixed terminal environment and normalizes output.

    Typer reads `GITHUB_ACTIONS`, `FORCE_COLOR`, `PY_COLORS` and `TERMINAL_WIDTH`
    once at import time. On CI they force a terminal, which Rich then sizes at 80
    columns because `TERM` is `dumb`. The runner pins those module settings so
    snapshots render identically on every machine.
    """

    ENVIRONMENT: ClassVar[dict[str, str]] = {"COLUMNS": "100", "NO_COLOR": "1", "TERM": "dumb"}

    def __init__(self, home: Path, backend: str) -> None:
        """Initialize the runner.

        Args:
            home: Data directory used as `PGRAPH_HOME`.
            backend: Storage backend name (`sqlite` or `filesystem`).
        """
        self.runner = CliRunner()
        self.normalizer = GoldenNormalizer(temp_root=str(home))
        self.environment = dict(self.ENVIRONMENT, PGRAPH_HOME=str(home), PGRAPH_BACKEND=backend)

    def run(self, *arguments: str) -> dict[str, object]:
        """Invoke the CLI and return the normalized exit code and output."""
        with (
            mock.patch.object(typer.rich_utils, "FORCE_TERMINAL", False),
            mock.patch.object(typer.rich_utils, "MAX_WIDTH", None),
        ):
            result = self.runner.invoke(cli, list(arguments), env=self.environment)
        return {
            "args": self.normalizer.text(" ".join(arguments)),
            "exit_code": result.exit_code,
            "exception": type(result.exception).__name__ if result.exception else None,
            "output": self.normalizer.text(result.output),
        }


class TestGoldenCli(MethodosTestCase):
    """CLI text and behaviour must not change during refactoring."""

    COMMANDS = (
        "init",
        "inspect",
        "serve",
        "replay",
        "backup",
        "verify-backup",
        "restore-backup",
        "evolve",
        "eval",
    )

    def test_help_text(self, tmp_path: Path, snapshot: SnapshotAssertion) -> None:
        runner = GoldenCliRunner(tmp_path, "sqlite")
        outputs = [runner.run("--help")]
        outputs.extend(runner.run(command, "--help") for command in self.COMMANDS)
        assert outputs == snapshot

    @pytest.mark.parametrize("backend", ["sqlite", "filesystem"])
    def test_graph_lifecycle(
        self, tmp_path: Path, backend: str, snapshot: SnapshotAssertion
    ) -> None:
        runner = GoldenCliRunner(tmp_path, backend)
        source = tmp_path / "source.json"
        source.write_text(
            json.dumps(
                {
                    "id": "ignored",
                    "nodes": {"start": {"id": "start"}, "end": {"id": "end"}},
                    "terminal_ids": ["end"],
                    "metadata": {"origin": "golden"},
                }
            )
        )
        outputs = [
            runner.run("init", "--graph-id", "empty"),
            runner.run("inspect", "--graph-id", "empty"),
            runner.run("init", "--graph-id", "imported", "--from-path", str(source)),
            runner.run("inspect", "--graph-id", "imported"),
            runner.run("inspect", "--graph-id", "missing"),
            runner.run("replay", "--graph-id", "imported"),
            runner.run("replay", "--graph-id", "imported", "--limit", "0"),
        ]
        assert outputs == snapshot


class TestGoldenBackup(MethodosTestCase):
    """Backup, verification and restore must keep their contract."""

    def test_sqlite_round_trip(self, tmp_path: Path, snapshot: SnapshotAssertion) -> None:
        runner = GoldenCliRunner(tmp_path, "sqlite")
        backup = tmp_path / "backup.db"
        restored = tmp_path / "restored" / "methodos.db"
        corrupt = tmp_path / "corrupt.db"
        corrupt.write_bytes(b"not a database")
        outputs = [
            runner.run("init", "--graph-id", "kept"),
            runner.run("backup", str(backup)),
            runner.run("backup", str(backup)),
            runner.run("verify-backup", str(backup)),
            runner.run("verify-backup", str(corrupt)),
            runner.run("restore-backup", str(backup), str(restored)),
            runner.run("restore-backup", str(backup), str(restored)),
        ]
        restored_runner = GoldenCliRunner(tmp_path / "restored", "sqlite")
        outputs.append(restored_runner.run("inspect", "--graph-id", "kept"))
        assert outputs == snapshot

    def test_filesystem_backend_refuses(self, tmp_path: Path, snapshot: SnapshotAssertion) -> None:
        runner = GoldenCliRunner(tmp_path, "filesystem")
        target = str(tmp_path / "backup.db")
        outputs = [
            runner.run("backup", target),
            runner.run("verify-backup", target),
            runner.run("restore-backup", target, str(tmp_path / "out.db")),
        ]
        assert outputs == snapshot

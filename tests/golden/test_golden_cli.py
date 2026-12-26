"""Golden snapshots of CLI help text and command output."""

from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar

import pytest
from syrupy.assertion import SnapshotAssertion
from typer.testing import CliRunner

from methodos.cli import cli
from tests.golden.normalizer import GoldenNormalizer


class GoldenCliRunner:
    """Runs CLI commands in a fixed terminal environment and normalizes output."""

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
        result = self.runner.invoke(cli, list(arguments), env=self.environment)
        return {
            "args": self.normalizer.text(" ".join(arguments)),
            "exit_code": result.exit_code,
            "exception": type(result.exception).__name__ if result.exception else None,
            "output": self.normalizer.text(result.output),
        }


class TestGoldenCli:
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

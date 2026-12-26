"""Tests for the import-time behaviour of `methodos.service` and its ASGI entry point."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar

import methodos.service


class IsolatedInterpreter:
    """Runs Python code in a fresh interpreter with a controlled environment."""

    PASSED_THROUGH: ClassVar[tuple[str, ...]] = ("PATH", "HOME", "SYSTEMROOT", "VIRTUAL_ENV")

    @classmethod
    def run(cls, code: str, environ: Mapping[str, str]) -> subprocess.CompletedProcess[str]:
        """Run `code` with only `environ` plus the variables needed to start Python.

        Args:
            code: Python source to execute.
            environ: Extra environment variables.

        Returns:
            The finished process with captured text output.
        """
        base = {name: os.environ[name] for name in cls.PASSED_THROUGH if name in os.environ}
        return subprocess.run(
            [sys.executable, "-c", code],
            env={**base, **environ},
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )


class TestServicePackageImport:
    MODULES: ClassVar[tuple[str, ...]] = (
        "methodos.service",
        "methodos.service.app",
        "methodos.service.budgets",
        "methodos.service.errors",
        "methodos.service.metrics",
        "methodos.service.middleware",
        "methodos.service.models",
        "methodos.service.routes",
        "methodos.service.runners",
        "methodos.service.security",
        "methodos.service.settings",
    )

    def test_importing_service_modules_has_no_side_effects(self, tmp_path: Path) -> None:
        home = tmp_path / "home"
        code = "import importlib\nfor name in {names!r}:\n    importlib.import_module(name)\n"
        result = IsolatedInterpreter.run(
            code.format(names=self.MODULES),
            {
                "PGRAPH_HOME": str(home),
                "METHODOS_ENV": "production",
                "METHODOS_LOG_FORMAT": "bogus",
            },
        )
        assert result.returncode == 0, result.stderr
        assert not home.exists()

    def test_service_package_does_not_export_an_application(self) -> None:
        assert "app" not in methodos.service.__all__


class TestAsgiEntryPoint:
    def test_configures_logging_from_environment_before_building(self, tmp_path: Path) -> None:
        code = (
            "import structlog\n"
            "from fastapi import FastAPI\n"
            "from methodos.service.asgi import app\n"
            "assert isinstance(app, FastAPI)\n"
            "structlog.get_logger('probe').warning('entry_point_probe')\n"
        )
        result = IsolatedInterpreter.run(
            code,
            {"PGRAPH_HOME": str(tmp_path), "METHODOS_LOG_FORMAT": "json"},
        )
        assert result.returncode == 0, result.stderr
        records = [json.loads(line) for line in result.stderr.splitlines() if line.strip()]
        assert any(record["event"] == "entry_point_probe" for record in records)

    def test_rejects_invalid_logging_variables(self, tmp_path: Path) -> None:
        result = IsolatedInterpreter.run(
            "import methodos.service.asgi\n",
            {"PGRAPH_HOME": str(tmp_path), "METHODOS_LOG_FORMAT": "bogus"},
        )
        assert result.returncode != 0
        assert "METHODOS_LOG_FORMAT" in result.stderr

    def test_fails_closed_for_unsafe_environment(self, tmp_path: Path) -> None:
        result = IsolatedInterpreter.run(
            "import methodos.service.asgi\n",
            {"PGRAPH_HOME": str(tmp_path), "METHODOS_ENV": "production"},
        )
        assert result.returncode != 0
        assert "METHODOS_ENV=production requires" in result.stderr

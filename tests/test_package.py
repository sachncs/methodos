"""Sanity test for the package skeleton; replaced as phases land."""

from __future__ import annotations

import tomllib
from importlib import import_module
from pathlib import Path

import methodos

PUBLIC_MODULES = (
    "methodos.adapter",
    "methodos.evolution",
    "methodos.domain.analysis",
    "methodos.domain.edits",
    "methodos.domain.locality",
    "methodos.guidance",
    "methodos.jobs",
    "methodos.llm",
    "methodos.migrations",
    "methodos.storage",
    "methodos.domain.schema",
    "methodos.service",
)


class TestPackage:
    """The installed package exposes its version, entry point and public API."""

    def test_version_is_string(self) -> None:
        assert isinstance(methodos.__version__, str)
        with (Path(__file__).resolve().parent.parent / "pyproject.toml").open("rb") as handle:
            expected = tomllib.load(handle)["project"]["version"]
        assert methodos.__version__ == expected

    def test_package_imports(self) -> None:
        assert methodos is not None
        for name in (
            "AgentState",
            "GuidanceCache",
            "LLMClient",
            "LiteLLMClient",
            "PGAdapter",
            "Solver",
        ):
            assert name in methodos.__all__
            assert hasattr(methodos, name)

    def test_readme_primary_api_symbols_are_root_exports(self) -> None:
        """Keep the documented quick-start import path executable."""
        namespace: dict[str, object] = {}
        exec(
            "from methodos import AgentState, LiteLLMClient, PGAdapter, Solver",
            namespace,
        )
        assert all(
            name in namespace for name in ("AgentState", "LiteLLMClient", "PGAdapter", "Solver")
        )

    def test_console_script_targets_typer_application(self) -> None:
        """The installed executable must invoke Typer, not its callback function."""
        project = Path(__file__).parents[1] / "pyproject.toml"
        with project.open("rb") as stream:
            config = tomllib.load(stream)
        assert config["project"]["scripts"]["methodos"] == "methodos.cli:cli"

    def test_declared_public_exports_resolve(self) -> None:
        """Prevent a documented public symbol from becoming an import-time ghost."""
        for module_name in PUBLIC_MODULES:
            module = import_module(module_name)
            for symbol in module.__all__:
                assert hasattr(module, symbol), f"{module_name}.{symbol} is not defined"

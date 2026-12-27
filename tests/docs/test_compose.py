"""docker/compose.yml forwards every documented `METHODOS_*` service variable."""

from __future__ import annotations

import re
from pathlib import Path
from typing import ClassVar

import pytest

from methodos.logs import LoggingConfigurator
from methodos.service.settings import ServiceSettings, TokenBudgetSettings
from tests.support.base import MethodosTestCase


class TestComposeEnvironment(MethodosTestCase):
    ROOT: ClassVar[Path] = Path(__file__).resolve().parents[2]
    ENTRY: ClassVar[re.Pattern[str]] = re.compile(r"^      ([A-Z0-9_]+): (.*)$")
    FORWARDED: ClassVar[re.Pattern[str]] = re.compile(r"^\$\{([A-Z0-9_]+):-([^}]*)\}$")
    TABLE_ROW: ClassVar[re.Pattern[str]] = re.compile(r"^\| `(METHODOS_[A-Z0-9_]+)` \|")

    @classmethod
    def compose_environment(cls) -> dict[str, str]:
        """Return the `methodos` service's environment block as written."""
        lines = (cls.ROOT / "docker" / "compose.yml").read_text().splitlines()
        start = lines.index("    environment:") + 1
        entries: dict[str, str] = {}
        for line in lines[start:]:
            match = cls.ENTRY.match(line)
            if match is None:
                break
            entries[match.group(1)] = match.group(2)
        return entries

    @classmethod
    def documented_variables(cls) -> set[str]:
        """Return the `METHODOS_*` names in the deployment variable table."""
        lines = (cls.ROOT / "docs" / "deployment.md").read_text().splitlines()
        return {match.group(1) for line in lines if (match := cls.TABLE_ROW.match(line))}

    @classmethod
    def resolved_defaults(cls) -> dict[str, str]:
        """Return the environment compose passes when no variable is set on the host."""
        resolved: dict[str, str] = {}
        for name, value in cls.compose_environment().items():
            match = cls.FORWARDED.match(value)
            resolved[name] = value if match is None else match.group(2)
        return resolved

    def test_forwards_every_documented_service_variable(self) -> None:
        environment = self.compose_environment()
        documented = self.documented_variables()
        assert "METHODOS_LOG_FORMAT" in documented
        missing = sorted(name for name in documented if name not in environment)
        assert missing == []
        for name in documented:
            match = self.FORWARDED.match(environment[name])
            assert match is not None and match.group(1) == name, name

    def test_does_not_forward_the_removed_single_api_key(self) -> None:
        assert "METHODOS_API_KEY" not in self.compose_environment()

    def test_defaults_pass_startup_validation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        defaults = self.resolved_defaults() | {"METHODOS_ENV": "development"}
        for name, value in defaults.items():
            monkeypatch.setenv(name, value)
        settings = ServiceSettings.from_env(defaults)
        budget = TokenBudgetSettings.from_env(defaults)
        configurator = LoggingConfigurator.from_env()
        assert (settings.rate_limit_per_minute, settings.max_body_bytes) == (0, 1024 * 1024)
        assert budget.limits() is None
        assert configurator.json_output is False

"""Every metric referenced by the shipped Prometheus rules and Grafana dashboard exists."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from methodos.service import ApiApplication
from methodos.storage import SQLiteRepository
from tests.conftest import ScriptedLLM


class MetricsContract:
    """Reads metric references from ops configs and exposed series from the app."""

    ROOT = Path(__file__).resolve().parent.parent
    CONFIGS = (
        ROOT / "docker" / "prometheus-rules.yml",
        ROOT / "docker" / "grafana-dashboard.json",
    )
    NAME_PATTERN = re.compile(r"\bmethodos_[a-z_]+\b")
    SAMPLE_PATTERN = re.compile(r"^(methodos_[a-z_]+)", re.MULTILINE)

    @classmethod
    def referenced(cls) -> set[str]:
        """Return metric names used in the ops configuration files."""
        names: set[str] = set()
        for path in cls.CONFIGS:
            names.update(cls.NAME_PATTERN.findall(path.read_text()))
        return names

    @classmethod
    def exposed(cls, exposition: str) -> set[str]:
        """Return series names present in a Prometheus text exposition."""
        names = set(cls.SAMPLE_PATTERN.findall(exposition))
        names.update(
            line.split()[2] for line in exposition.splitlines() if line.startswith("# TYPE ")
        )
        return names


class TestMetricsContract:
    @pytest.fixture
    def client(self, tmp_path: Path) -> Iterator[TestClient]:
        app = ApiApplication.from_env(
            repo=SQLiteRepository(db_path=tmp_path / "metrics.db"),
            llm=ScriptedLLM(responses=["guidance"]),
        ).build()
        with TestClient(app) as test_client:
            yield test_client

    def test_configs_reference_metrics(self) -> None:
        assert MetricsContract.referenced()

    def test_every_referenced_metric_is_exposed(self, client: TestClient) -> None:
        client.get("/health")
        client.get("/v1/graphs/missing")
        exposed = MetricsContract.exposed(client.get("/metrics").text)
        missing = sorted(MetricsContract.referenced() - exposed)
        assert missing == []

    def test_unknown_methods_share_one_label(self, client: TestClient) -> None:
        assert client.request("FOO123", "/health").status_code == 405
        client.request("PROPFIND", "/v1/graphs/missing")
        exposition = client.get("/metrics").text
        assert "FOO123" not in exposition
        assert "PROPFIND" not in exposition
        assert 'methodos_http_requests_total{method="other",status="405"}' in exposition
        assert 'methodos_http_request_duration_seconds_count{method="other"}' in exposition

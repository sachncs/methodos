"""Golden snapshots of the REST contract and a scripted HTTP session."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from syrupy.assertion import SnapshotAssertion

from methodos.domain.schema import Node, ProceduralGraph
from methodos.jobs import SQLiteEvolutionJobStore, StoreBackedEvolutionRunner
from methodos.service import ApiApplication
from methodos.storage import SQLiteRepository
from tests.conftest import ScriptedLLM
from tests.golden.normalizer import GoldenNormalizer


class GoldenHttpRecorder:
    """Records normalized request/response pairs from a TestClient."""

    VISIBLE_HEADERS = (
        "content-type",
        "retry-after",
        "x-ratelimit-limit",
        "x-ratelimit-remaining",
        "cache-control",
        "x-content-type-options",
    )

    def __init__(self, client: TestClient, normalizer: GoldenNormalizer) -> None:
        """Initialize the recorder."""
        self.client = client
        self.normalizer = normalizer
        self.records: list[dict[str, Any]] = []

    def call(
        self,
        method: str,
        path: str,
        *,
        headers: dict[str, str] | None = None,
        json: Any = None,
    ) -> dict[str, Any]:
        """Issue a request and record the normalized exchange."""
        response = self.client.request(method, path, headers=headers or {}, json=json)
        try:
            body: Any = response.json()
        except ValueError:
            body = response.text[:200]
        record = {
            "request": f"{method} {path}",
            "status": response.status_code,
            "headers": {
                name: response.headers[name]
                for name in self.VISIBLE_HEADERS
                if name in response.headers
            },
            "body": self.normalizer.value(body),
        }
        self.records.append(record)
        return record

    def metric_types(self, path: str) -> dict[str, Any]:
        """Record the metric families at `path`.

        Values are volatile, and `*_created` gauges only appear once a labelled
        series has been touched (which depends on test order), so both are
        left out.
        """
        response = self.client.get(path)
        families = sorted(
            line.removeprefix("# TYPE ")
            for line in response.text.splitlines()
            if line.startswith("# TYPE methodos") and "_created " not in line
        )
        record = {"request": f"GET {path}", "status": response.status_code, "body": families}
        self.records.append(record)
        return record


class TestGoldenApi:
    """The REST surface must not change during refactoring."""

    TENANT_KEY = "acme-key-0123456789abcdef"
    OTHER_KEY = "zeta-key-0123456789abcdef"

    @pytest.fixture
    def tenant_client(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> Iterator[TestClient]:
        """App with two tenants, roles and a small rate limit."""
        monkeypatch.setenv("METHODOS_TENANT_KEYS", f"acme:{self.TENANT_KEY},zeta:{self.OTHER_KEY}")
        monkeypatch.setenv(
            "METHODOS_API_KEY_ROLES",
            f"{self.TENANT_KEY}=reader|writer|operator,{self.OTHER_KEY}=reader",
        )
        monkeypatch.setenv("METHODOS_RATE_LIMIT_PER_MINUTE", "11")
        repo = SQLiteRepository(db_path=tmp_path / "golden.db")
        llm = ScriptedLLM(responses=["golden-guidance"] * 10)
        runner = StoreBackedEvolutionRunner(store=SQLiteEvolutionJobStore(tmp_path / "jobs.db"))
        app = ApiApplication.from_env(repo=repo, llm=llm, evolution_runner=runner).build()
        with TestClient(app) as client:
            yield client

    @pytest.fixture
    def open_client(self, tmp_path: Path) -> Iterator[TestClient]:
        """Unauthenticated development app with one seeded graph."""
        repo = SQLiteRepository(db_path=tmp_path / "open.db")
        graph = ProceduralGraph(
            id="seed",
            nodes={"start": Node(id="start"), "answer": Node(id="answer")},
            terminal_ids={"answer"},
        )
        asyncio.run(repo.save_graph(graph))
        llm = ScriptedLLM(responses=["golden-guidance"] * 10)
        with TestClient(ApiApplication.from_env(repo=repo, llm=llm).build()) as client:
            yield client

    def test_openapi_contract(self, open_client: TestClient, snapshot: SnapshotAssertion) -> None:
        assert open_client.get("/openapi.json").json() == snapshot

    def test_open_session(
        self, open_client: TestClient, tmp_path: Path, snapshot: SnapshotAssertion
    ) -> None:
        recorder = GoldenHttpRecorder(open_client, GoldenNormalizer(temp_root=str(tmp_path)))
        recorder.call("GET", "/health")
        recorder.call("GET", "/ready")
        recorder.call("GET", "/v1/graphs/seed")
        recorder.call("GET", "/v1/graphs/missing")
        recorder.call("GET", "/v1/graphs/bad%20id")
        recorder.call("POST", "/v1/graphs", json={"id": "flow"})
        recorder.call("POST", "/v1/graphs", json={"id": "flow"})
        recorder.call("POST", "/v1/graphs", json={"id": "copy", "from_graph_id": "seed"})
        recorder.call("POST", "/v1/graphs", json={"id": "copy2", "from_graph_id": "nope"})
        recorder.call("POST", "/v1/graphs", json={"id": "bad id"})
        recorder.call(
            "POST",
            "/v1/graphs/seed/guidance",
            json={"query": "who wrote it?", "trajectory": [["start", "ok"]]},
        )
        recorder.call("POST", "/v1/graphs/seed/guidance", json={"query": ""})
        recorder.call("POST", "/v1/graphs/seed/snapshot/v1")
        recorder.call("POST", "/v1/graphs/seed/snapshot/v1", headers={"If-Match": "x"})
        recorder.call("POST", "/v1/graphs/seed/snapshot/v1", headers={"If-Match": "-1"})
        recorder.call("POST", "/v1/graphs/seed/snapshot/v1", headers={"If-Match": "0"})
        recorder.call("POST", "/v1/graphs/seed/snapshot/v1", headers={"If-Match": "7"})
        updated = {
            "id": "seed",
            "nodes": {
                "start": {"id": "start"},
                "search": {"id": "search", "description": "search the web"},
                "answer": {"id": "answer"},
            },
            "edges": [
                {
                    "src": "start",
                    "dst": "search",
                    "relation": "leads_to",
                    "attribute": {
                        "condition": "need facts",
                        "guidance": "query narrowly",
                        "pitfalls": "avoid the full question",
                    },
                },
                {
                    "src": "search",
                    "dst": "answer",
                    "relation": "leads_to",
                    "attribute": {
                        "condition": "have facts",
                        "guidance": "answer briefly",
                        "pitfalls": "do not speculate",
                    },
                },
            ],
            "terminal_ids": ["answer"],
            "revision": 0,
        }
        recorder.call("PUT", "/v1/graphs/seed", json=updated)
        recorder.call("PUT", "/v1/graphs/seed", headers={"If-Match": "0"}, json=updated)
        recorder.call("PUT", "/v1/graphs/seed", headers={"If-Match": "0"}, json=updated)
        recorder.call("PUT", "/v1/graphs/other", headers={"If-Match": "0"}, json=updated)
        recorder.call(
            "POST",
            "/v1/graphs/seed/guidance",
            json={"query": "who wrote it?", "trajectory": [["search", "found it"]]},
        )
        recorder.call("POST", "/v1/graphs/seed/rollback/v1", headers={"If-Match": "1"})
        recorder.call("POST", "/v1/graphs/seed/rollback/nope", headers={"If-Match": "2"})
        recorder.call("GET", "/v1/graphs/seed")
        recorder.call("POST", "/v1/graphs/seed/evolve", json={"k_rounds": 1})
        recorder.call("POST", "/v1/graphs/seed/evolve", json={"k_rounds": 0})
        recorder.call("GET", "/v1/evolution/jobs/unknown")
        recorder.metric_types("/metrics")
        assert recorder.records == snapshot

    def test_tenant_session(
        self, tenant_client: TestClient, tmp_path: Path, snapshot: SnapshotAssertion
    ) -> None:
        recorder = GoldenHttpRecorder(tenant_client, GoldenNormalizer(temp_root=str(tmp_path)))
        writer = {"x-api-key": self.TENANT_KEY}
        reader = {"x-api-key": self.OTHER_KEY}
        recorder.call("GET", "/health")
        recorder.call("GET", "/v1/graphs/shared")
        recorder.call("GET", "/v1/graphs/shared", headers={"x-api-key": "wrong"})
        recorder.call("POST", "/v1/graphs", headers=writer, json={"id": "shared"})
        recorder.call("GET", "/v1/graphs/shared", headers=writer)
        recorder.call("GET", "/v1/graphs/shared", headers=reader)
        recorder.call("POST", "/v1/graphs", headers=reader, json={"id": "mine"})
        recorder.call(
            "POST",
            "/v1/graphs/shared/evolve",
            headers=dict(writer, **{"Idempotency-Key": "golden-key-1"}),
            json={"k_rounds": 1},
        )
        recorder.call(
            "POST",
            "/v1/graphs/shared/evolve",
            headers=dict(writer, **{"Idempotency-Key": "golden-key-1"}),
            json={"k_rounds": 1},
        )
        recorder.call(
            "POST",
            "/v1/graphs/shared/evolve",
            headers=dict(writer, **{"Idempotency-Key": "golden-key-1"}),
            json={"k_rounds": 2},
        )
        recorder.call(
            "POST",
            "/v1/graphs/shared/evolve",
            headers=dict(writer, **{"Idempotency-Key": "bad key!"}),
            json={"k_rounds": 1},
        )
        for _ in range(6):
            recorder.call("GET", "/v1/graphs/shared", headers=writer)
        assert recorder.records == snapshot

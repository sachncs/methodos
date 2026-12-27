"""Tests for `methodos.service.routes`."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from methodos.domain.schema import ProceduralGraph
from methodos.jobs import SQLiteEvolutionJobStore, StoreBackedEvolutionRunner
from methodos.service import ApiApplication
from methodos.storage import SQLiteRepository
from tests.conftest import ScriptedLLM
from tests.service.support import (
    CheckingRunner,
    ConflictingIdempotentRunner,
    DeduplicatingRunner,
    HangingLLM,
    QueuedStatusRunner,
    ServiceTestCase,
    StaticRunner,
)


class TestGetGraph(ServiceTestCase):
    def test_returns_seeded_graph(self, client: TestClient) -> None:
        response = client.get("/v1/graphs/g1")
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == "g1"
        assert "start" in data["nodes"]

    def test_missing_graph_returns_404(self, client: TestClient) -> None:
        response = client.get("/v1/graphs/nope")
        assert response.status_code == 404
        assert response.json()["detail"] == "graph not found"
        assert response.json()["code"] == "not_found"
        assert response.json()["request_id"]


class TestCreateGraph(ServiceTestCase):
    def test_creates_empty_graph(self, client: TestClient) -> None:
        response = client.post(
            "/v1/graphs",
            json={"id": "new"},
        )
        assert response.status_code == 201
        assert response.json()["id"] == "new"
        # Subsequent GET retrieves it
        assert client.get("/v1/graphs/new").status_code == 200

    def test_creates_from_existing(self, client: TestClient) -> None:
        response = client.post(
            "/v1/graphs",
            json={"id": "clone", "from_graph_id": "g1"},
        )
        assert response.status_code == 201
        assert response.json()["id"] == "clone"
        # Cloned graph has the same nodes as g1
        cloned = client.get("/v1/graphs/clone").json()
        assert set(cloned["nodes"].keys()) == {"start", "search", "answer"}

    def test_clone_missing_source_returns_404(self, client: TestClient) -> None:
        response = client.post(
            "/v1/graphs",
            json={"id": "x", "from_graph_id": "missing"},
        )
        assert response.status_code == 404

    def test_extra_fields_rejected(self, client: TestClient) -> None:
        response = client.post(
            "/v1/graphs",
            json={"id": "x", "extra": "bad"},
        )
        assert response.status_code == 422  # pydantic validation error

    def test_empty_id_rejected(self, client: TestClient) -> None:
        response = client.post("/v1/graphs", json={"id": ""})
        assert response.status_code == 422

    def test_duplicate_id_returns_conflict(self, client: TestClient) -> None:
        response = client.post("/v1/graphs", json={"id": "g1"})
        assert response.status_code == 409

    def test_path_unsafe_id_rejected(self, client: TestClient) -> None:
        response = client.post("/v1/graphs", json={"id": "../escape"})
        assert response.status_code == 422


class TestGetGuidance(ServiceTestCase):
    def test_returns_guidance_text(self, client: TestClient) -> None:
        response = client.post(
            "/v1/graphs/g1/guidance",
            json={"query": "What?", "trajectory": [], "window": 3, "guidance_hops": 2},
        )
        assert response.status_code == 200
        data = response.json()
        assert "guidance" in data
        assert data["guidance"] == "guidance-text"

    def test_passes_tenant_graph_budget_scope(self, seeded_repo: SQLiteRepository) -> None:
        llm = ScriptedLLM(responses=["scoped-guidance"])
        app = ApiApplication.from_env(repo=seeded_repo, llm=llm).build()
        with TestClient(app) as scoped_client:
            response = scoped_client.post(
                "/v1/graphs/g1/guidance",
                json={"query": "What?"},
            )

        assert response.status_code == 200
        assert llm.calls[0]["budget_scope"] == "default:g1"

    async def test_cancelled_asgi_request_cancels_provider_call(
        self, seeded_repo: SQLiteRepository
    ) -> None:
        llm = HangingLLM()
        app = ApiApplication.from_env(repo=seeded_repo, llm=llm).build()
        transport = httpx.ASGITransport(app=app)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=transport, base_url="http://test") as http_client,
        ):
            request_task = asyncio.create_task(
                http_client.post(
                    "/v1/graphs/g1/guidance",
                    json={"query": "cancel me"},
                )
            )
            await asyncio.wait_for(llm.started.wait(), timeout=2.0)
            request_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request_task
        assert llm.cancelled.is_set()

    def test_missing_graph_returns_404(self, client: TestClient) -> None:
        response = client.post(
            "/v1/graphs/nope/guidance",
            json={"query": "What?"},
        )
        assert response.status_code == 404

    def test_with_trajectory(self, client: TestClient) -> None:
        response = client.post(
            "/v1/graphs/g1/guidance",
            json={
                "query": "Q?",
                "trajectory": [["start", "obs1"], ["search", "obs2"]],
                "window": 2,
                "guidance_hops": 1,
            },
        )
        assert response.status_code == 200

    def test_window_validation(self, client: TestClient) -> None:
        # Negative window rejected
        response = client.post(
            "/v1/graphs/g1/guidance",
            json={"query": "Q?", "window": -1},
        )
        assert response.status_code == 422
        # Window > 20 rejected
        response = client.post(
            "/v1/graphs/g1/guidance",
            json={"query": "Q?", "window": 100},
        )
        assert response.status_code == 422

    def test_guidance_hops_validation(self, client: TestClient) -> None:
        response = client.post(
            "/v1/graphs/g1/guidance",
            json={"query": "Q?", "guidance_hops": 100},
        )
        assert response.status_code == 422

    def test_extra_fields_rejected(self, client: TestClient) -> None:
        response = client.post(
            "/v1/graphs/g1/guidance",
            json={"query": "Q?", "extra": "bad"},
        )
        assert response.status_code == 422

    def test_malformed_trajectory_pair_rejected(self, client: TestClient) -> None:
        response = client.post(
            "/v1/graphs/g1/guidance",
            json={"query": "Q?", "trajectory": [["only-action"]]},
        )
        assert response.status_code == 422
        assert response.json()["code"] == "invalid_request"


class TestUpdateGraph(ServiceTestCase):
    def test_requires_if_match(self, client: TestClient) -> None:
        response = client.put("/v1/graphs/g1", json={"id": "g1"})
        assert response.status_code == 428

    def test_compare_and_swap_updates_graph(self, client: TestClient) -> None:
        graph = client.get("/v1/graphs/g1").json()
        graph["nodes"]["answer"]["description"] = "updated"
        response = client.put(
            "/v1/graphs/g1",
            headers={"If-Match": "0"},
            json=graph,
        )
        assert response.status_code == 200
        assert response.json()["revision"] == 1
        stale = client.put(
            "/v1/graphs/g1",
            headers={"If-Match": "0"},
            json=graph,
        )
        assert stale.status_code == 409
        assert stale.json()["code"] == "conflict"

    def test_rejects_invalid_if_match(self, client: TestClient) -> None:
        graph = client.get("/v1/graphs/g1").json()
        response = client.put("/v1/graphs/g1", headers={"If-Match": "old"}, json=graph)
        assert response.status_code == 400
        assert response.json()["code"] == "invalid_request"

    def test_rejects_negative_if_match(self, client: TestClient) -> None:
        graph = client.get("/v1/graphs/g1").json()
        response = client.put("/v1/graphs/g1", headers={"If-Match": "-1"}, json=graph)
        assert response.status_code == 400

    def test_rejects_path_body_mismatch(self, client: TestClient) -> None:
        response = client.put(
            "/v1/graphs/g1",
            headers={"If-Match": "0"},
            json={"id": "other"},
        )
        assert response.status_code == 422

    def test_missing_graph_returns_404(self, client: TestClient) -> None:
        response = client.put(
            "/v1/graphs/missing",
            headers={"If-Match": "0"},
            json={"id": "missing"},
        )
        assert response.status_code == 404

    async def test_parallel_cas_writers_allow_only_one_revision_winner(
        self,
        seeded_repo: SQLiteRepository,
        graph: ProceduralGraph,
    ) -> None:
        app = ApiApplication.from_env(repo=seeded_repo, llm=ScriptedLLM(responses=["x"])).build()
        with TestClient(app) as concurrent_client:
            responses = await asyncio.gather(
                *(
                    asyncio.to_thread(
                        concurrent_client.put,
                        "/v1/graphs/g1",
                        headers={"If-Match": "0"},
                        json=graph.model_dump(mode="json"),
                    )
                    for _ in range(8)
                )
            )
        statuses = [response.status_code for response in responses]
        assert statuses.count(200) == 1
        assert statuses.count(409) == len(statuses) - 1


class TestEvolveEndpoint(ServiceTestCase):
    def test_returns_501(self, client: TestClient) -> None:
        response = client.post(
            "/v1/graphs/g1/evolve",
            json={"k_rounds": 5},
        )
        assert response.status_code == 501
        body = response.json()
        assert "Python SDK" in body["detail"]

    def test_rejects_evolution_for_missing_graph(
        self,
        seeded_repo: SQLiteRepository,
    ) -> None:
        app = ApiApplication.from_env(
            repo=seeded_repo,
            llm=ScriptedLLM(responses=["x"]),
            evolution_runner=StaticRunner(),
        ).build()
        with TestClient(app) as runner_client:
            response = runner_client.post(
                "/v1/graphs/missing/evolve",
                json={"k_rounds": 5},
            )
        assert response.status_code == 404
        assert response.json()["detail"] == "graph not found"

    def test_idempotency_conflict_is_a_structured_conflict(
        self,
        seeded_repo: SQLiteRepository,
    ) -> None:
        app = ApiApplication.from_env(
            repo=seeded_repo,
            llm=ScriptedLLM(responses=["x"]),
            evolution_runner=ConflictingIdempotentRunner(),
        ).build()
        with TestClient(app) as runner_client:
            response = runner_client.post(
                "/v1/graphs/g1/evolve",
                headers={"Idempotency-Key": "retry-1"},
                json={"k_rounds": 5},
            )
        assert response.status_code == 409
        assert response.json()["detail"] == "idempotency key was used for a different request"

    def test_tenant_scoped_runner_hides_job_status_from_other_tenants(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("METHODOS_TENANT_KEYS", "alpha:key-alpha,beta:key-beta")
        monkeypatch.setenv(
            "METHODOS_API_KEY_ROLES",
            "key-alpha=operator,key-beta=operator",
        )
        repo = SQLiteRepository(db_path=tmp_path / "tenant-service.db")
        jobs = SQLiteEvolutionJobStore(tmp_path / "tenant-jobs.db")
        app = ApiApplication.from_env(
            repo=repo,
            llm=ScriptedLLM(responses=["x"]),
            evolution_runner=StoreBackedEvolutionRunner(jobs),
        ).build()
        alpha_headers = {"X-API-Key": "key-alpha"}
        beta_headers = {"X-API-Key": "key-beta"}
        with TestClient(app) as runner_client:
            created = runner_client.post(
                "/v1/graphs",
                headers=alpha_headers,
                json={"id": "g1"},
            )
            assert created.status_code == 201
            queued = runner_client.post(
                "/v1/graphs/g1/evolve",
                headers=alpha_headers,
                json={"k_rounds": 2},
            )
            assert queued.status_code == 202
            job_id = queued.json()["job_id"]
            assert (
                runner_client.get(f"/v1/evolution/jobs/{job_id}", headers=alpha_headers).status_code
                == 200
            )
            assert (
                runner_client.get(f"/v1/evolution/jobs/{job_id}", headers=beta_headers).status_code
                == 404
            )
            retried = runner_client.post(
                "/v1/graphs/g1/evolve",
                headers={**alpha_headers, "Idempotency-Key": "tenant-retry"},
                json={"k_rounds": 2},
            )
            repeated = runner_client.post(
                "/v1/graphs/g1/evolve",
                headers={**alpha_headers, "Idempotency-Key": "tenant-retry"},
                json={"k_rounds": 2},
            )
            assert retried.status_code == repeated.status_code == 202
            assert retried.json()["job_id"] == repeated.json()["job_id"]

    def test_tenant_active_job_quota_returns_rate_limit(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("METHODOS_TENANT_KEYS", "alpha:key-alpha")
        monkeypatch.setenv("METHODOS_API_KEY_ROLES", "key-alpha=operator")
        repo = SQLiteRepository(db_path=tmp_path / "quota-service.db")
        jobs = SQLiteEvolutionJobStore(tmp_path / "quota-jobs.db")
        app = ApiApplication.from_env(
            repo=repo,
            llm=ScriptedLLM(responses=["x"]),
            evolution_runner=StoreBackedEvolutionRunner(jobs, max_active_jobs=1),
        ).build()
        headers = {"X-API-Key": "key-alpha"}
        with TestClient(app) as runner_client:
            assert (
                runner_client.post("/v1/graphs", headers=headers, json={"id": "g1"}).status_code
                == 201
            )
            first = runner_client.post(
                "/v1/graphs/g1/evolve", headers=headers, json={"k_rounds": 1}
            )
            second = runner_client.post(
                "/v1/graphs/g1/evolve", headers=headers, json={"k_rounds": 1}
            )
        assert first.status_code == 202
        assert second.status_code == 429

    def test_tenant_mode_rejects_unscoped_runner(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("METHODOS_TENANT_KEYS", "alpha:key-alpha")
        monkeypatch.setenv("METHODOS_API_KEY_ROLES", "key-alpha=operator")

        app = ApiApplication.from_env(
            repo=SQLiteRepository(db_path=tmp_path / "unscoped-service.db"),
            llm=ScriptedLLM(responses=["x"]),
            evolution_runner=StaticRunner(),
        ).build()
        headers = {"X-API-Key": "key-alpha"}
        with TestClient(app) as runner_client:
            assert (
                runner_client.post("/v1/graphs", headers=headers, json={"id": "g1"}).status_code
                == 201
            )
            queued = runner_client.post(
                "/v1/graphs/g1/evolve",
                headers=headers,
                json={"k_rounds": 1},
            )
            assert queued.status_code == 501
            status = runner_client.get("/v1/evolution/jobs/job-1", headers=headers)
            assert status.status_code == 501

    async def test_injected_runner_returns_accepted_job(
        self,
        seeded_repo: SQLiteRepository,
    ) -> None:
        app = ApiApplication.from_env(
            repo=seeded_repo,
            llm=ScriptedLLM(responses=["x"]),
            evolution_runner=CheckingRunner(),
        ).build()
        with TestClient(app) as runner_client:
            response = runner_client.post("/v1/graphs/g1/evolve", json={"k_rounds": 5})
        assert response.status_code == 202
        assert response.json() == {
            "detail": "evolution queued",
            "job_id": "job-1",
            "status": "queued",
        }

        with TestClient(app) as runner_client:
            status = runner_client.get("/v1/evolution/jobs/job-1")
        assert status.status_code == 200
        assert status.json()["status"] == "running"
        with TestClient(app) as runner_client:
            missing = runner_client.get("/v1/evolution/jobs/missing")
        assert missing.status_code == 404

        with TestClient(app) as runner_client:
            unsupported_retry = runner_client.post(
                "/v1/graphs/g1/evolve",
                headers={"Idempotency-Key": "retry-1"},
                json={"k_rounds": 5},
            )
        assert unsupported_retry.status_code == 501

    def test_idempotency_key_uses_runner_capability(
        self,
        seeded_repo: SQLiteRepository,
    ) -> None:
        runner = DeduplicatingRunner()
        app = ApiApplication.from_env(
            repo=seeded_repo,
            llm=ScriptedLLM(responses=["x"]),
            evolution_runner=runner,
        ).build()
        headers = {"Idempotency-Key": "retry-1"}
        with TestClient(app) as runner_client:
            first = runner_client.post(
                "/v1/graphs/g1/evolve", headers=headers, json={"k_rounds": 5}
            )
            second = runner_client.post(
                "/v1/graphs/g1/evolve", headers=headers, json={"k_rounds": 5}
            )
        assert first.status_code == second.status_code == 202
        assert first.json()["job_id"] == second.json()["job_id"] == "job-deduplicated"
        assert runner.calls == ["retry-1", "retry-1"]

    def test_invalid_idempotency_key_is_rejected(
        self,
        seeded_repo: SQLiteRepository,
    ) -> None:
        app = ApiApplication.from_env(
            repo=seeded_repo,
            llm=ScriptedLLM(responses=["x"]),
            evolution_runner=QueuedStatusRunner(),
        ).build()
        with TestClient(app) as runner_client:
            response = runner_client.post(
                "/v1/graphs/g1/evolve",
                headers={"Idempotency-Key": "bad key"},
                json={"k_rounds": 5},
            )
        assert response.status_code == 422

    def test_status_requires_configured_runner(self, client: TestClient) -> None:
        response = client.get("/v1/evolution/jobs/job-1")
        assert response.status_code == 501

    def test_rollback_requires_operator_role(
        self,
        seeded_repo: SQLiteRepository,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("METHODOS_API_KEYS", "writer-key,operator-key")
        monkeypatch.setenv(
            "METHODOS_API_KEY_ROLES",
            "writer-key=writer,operator-key=operator",
        )
        app = ApiApplication.from_env(repo=seeded_repo, llm=ScriptedLLM(responses=["x"])).build()
        with TestClient(app) as role_client:
            denied = role_client.post(
                "/v1/graphs/g1/rollback/release-1",
                headers={"x-api-key": "writer-key", "If-Match": "0"},
            )
            allowed = role_client.post(
                "/v1/graphs/g1/rollback/release-1",
                headers={"x-api-key": "operator-key", "If-Match": "0"},
            )
        assert denied.status_code == 403
        assert allowed.status_code == 404


class TestRollbackEndpoint(ServiceTestCase):
    async def test_rolls_back_with_revision_guard(
        self,
        client: TestClient,
        seeded_repo: SQLiteRepository,
    ) -> None:
        await seeded_repo.snapshot("g1", "release-1")
        graph = client.get("/v1/graphs/g1").json()
        graph["nodes"]["start"]["description"] = "changed"
        updated = client.put("/v1/graphs/g1", headers={"If-Match": "0"}, json=graph)
        assert updated.status_code == 200

        response = client.post(
            "/v1/graphs/g1/rollback/release-1",
            headers={"If-Match": "1"},
        )

        assert response.status_code == 200
        assert response.json()["revision"] == 2
        assert response.json()["nodes"]["start"]["description"] == ""

    def test_requires_if_match(self, client: TestClient) -> None:
        response = client.post("/v1/graphs/g1/rollback/release-1")
        assert response.status_code == 428

    def test_rejects_invalid_if_match(self, client: TestClient) -> None:
        response = client.post(
            "/v1/graphs/g1/rollback/release-1",
            headers={"If-Match": "old"},
        )
        assert response.status_code == 400

    def test_rejects_negative_if_match(self, client: TestClient) -> None:
        response = client.post(
            "/v1/graphs/g1/rollback/release-1",
            headers={"If-Match": "-1"},
        )
        assert response.status_code == 400

    def test_rejects_stale_if_match(
        self,
        client: TestClient,
        seeded_repo: SQLiteRepository,
    ) -> None:
        asyncio.run(seeded_repo.snapshot("g1", "release-1"))
        response = client.post(
            "/v1/graphs/g1/rollback/release-1",
            headers={"If-Match": "1"},
        )
        assert response.status_code == 409

    def test_missing_snapshot_returns_404(self, client: TestClient) -> None:
        response = client.post(
            "/v1/graphs/g1/rollback/missing",
            headers={"If-Match": "0"},
        )
        assert response.status_code == 404

    def test_rejects_unsafe_tag(self, client: TestClient) -> None:
        response = client.post(
            "/v1/graphs/g1/rollback/bad%20tag",
            headers={"If-Match": "0"},
        )
        assert response.status_code == 422


class TestSnapshotEndpoint(ServiceTestCase):
    def test_creates_snapshot_with_revision_guard(
        self,
        client: TestClient,
        seeded_repo: SQLiteRepository,
    ) -> None:
        response = client.post(
            "/v1/graphs/g1/snapshot/release-1",
            headers={"If-Match": "0"},
        )

        assert response.status_code == 201
        assert response.json() == {
            "graph_id": "g1",
            "tag": "release-1",
            "revision": 0,
        }

        stale = client.post(
            "/v1/graphs/g1/snapshot/release-2",
            headers={"If-Match": "1"},
        )
        assert stale.status_code == 409

    def test_requires_if_match(self, client: TestClient) -> None:
        response = client.post("/v1/graphs/g1/snapshot/release-1")
        assert response.status_code == 428

    def test_rejects_invalid_if_match(self, client: TestClient) -> None:
        response = client.post(
            "/v1/graphs/g1/snapshot/release-1",
            headers={"If-Match": "old"},
        )
        assert response.status_code == 400

    def test_rejects_unsafe_tag(self, client: TestClient) -> None:
        response = client.post(
            "/v1/graphs/g1/snapshot/bad%20tag",
            headers={"If-Match": "0"},
        )
        assert response.status_code == 422

    def test_requires_operator_role(
        self,
        seeded_repo: SQLiteRepository,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("METHODOS_API_KEYS", "writer-key,operator-key")
        monkeypatch.setenv(
            "METHODOS_API_KEY_ROLES",
            "writer-key=writer,operator-key=operator",
        )
        app = ApiApplication.from_env(repo=seeded_repo, llm=ScriptedLLM(responses=["x"])).build()
        with TestClient(app) as role_client:
            response = role_client.post(
                "/v1/graphs/g1/snapshot/release-1",
                headers={"x-api-key": "writer-key", "If-Match": "0"},
            )
        assert response.status_code == 403

    def test_missing_graph_returns_404(self, client: TestClient) -> None:
        response = client.post(
            "/v1/graphs/missing/snapshot/release-1",
            headers={"If-Match": "0"},
        )
        assert response.status_code == 404


class TestTenantConflictMessages(ServiceTestCase):
    KEY = "tenant-key-0123456789abcdef"

    @pytest.fixture
    def tenant_client(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> Iterator[TestClient]:
        """Client of a tenant-scoped service with an empty repository."""
        monkeypatch.setenv("METHODOS_TENANT_KEYS", f"acme:{self.KEY}")
        monkeypatch.setenv("METHODOS_API_KEY_ROLES", f"{self.KEY}=reader|writer|operator")
        repo = SQLiteRepository(db_path=tmp_path / "tenant.db")
        app = ApiApplication.from_env(repo=repo, llm=ScriptedLLM()).build()
        with TestClient(app, headers={"x-api-key": self.KEY}) as test_client:
            yield test_client

    def test_conflicts_name_the_public_graph_id(self, tenant_client: TestClient) -> None:
        assert tenant_client.post("/v1/graphs", json={"id": "g"}).status_code == 201
        duplicate = tenant_client.post("/v1/graphs", json={"id": "g"})
        stale_update = tenant_client.put(
            "/v1/graphs/g", headers={"If-Match": "5"}, json={"id": "g"}
        )
        stale_snapshot = tenant_client.post("/v1/graphs/g/snapshot/v1", headers={"If-Match": "5"})
        assert tenant_client.post("/v1/graphs/g/snapshot/v1", headers={"If-Match": "0"})
        stale_rollback = tenant_client.post("/v1/graphs/g/rollback/v1", headers={"If-Match": "5"})
        assert duplicate.json()["detail"] == "graph 'g' already exists"
        for response in (stale_update, stale_snapshot, stale_rollback):
            assert response.status_code == 409
            assert response.json()["detail"] == "graph 'g' is not at revision 5"

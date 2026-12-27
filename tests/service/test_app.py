"""Tests for `methodos.service.app` and the health routes."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import cast

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from methodos.domain.schema import Node, ProceduralGraph
from methodos.jobs import EvolutionJobWorker, SQLiteEvolutionJobStore, StoreBackedEvolutionRunner
from methodos.llm import LiteLLMClient, ScopedTokenBudget
from methodos.service import (
    ApiApplication,
    EvolveResponse,
    GraphCreateRequest,
    GuidanceResponse,
    HealthResponse,
    ServiceSettings,
)
from methodos.storage import FilesystemRepository, Repository, SQLiteRepository
from tests.conftest import ScriptedLLM
from tests.service.support import (
    BrokenRepository,
    ClosingLLM,
    FailingJobStore,
    NullExecutor,
    RepositoryWithProbe,
    ServiceTestCase,
    StaticRunner,
)


class TestApiApplicationConfiguration(ServiceTestCase):
    def test_configures_durable_scoped_budget(
        self, seeded_repo: SQLiteRepository, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("METHODOS_TOKEN_BUDGET_TOTAL", "100")
        monkeypatch.setenv("METHODOS_TOKEN_BUDGET_INPUT", "40")

        app = ApiApplication.from_env(repo=seeded_repo).build()

        with TestClient(app):
            assert isinstance(app.state.llm, LiteLLMClient)
            assert isinstance(app.state.llm.budget, ScopedTokenBudget)
            assert (
                asyncio.run(
                    app.state.llm.budget.budget_for("default:g1").reserve_async(
                        system="1234", user="1234", output_tokens=5
                    )
                )
                == 2
            )

    @pytest.mark.parametrize(
        ("environ", "model"),
        [
            ({}, "gpt-4o-mini"),
            ({"METHODOS_LLM_MODEL": "  "}, "gpt-4o-mini"),
            (
                {"METHODOS_LLM_MODEL": " anthropic/claude-sonnet-4-5 "},
                "anthropic/claude-sonnet-4-5",
            ),
        ],
    )
    def test_llm_model_variable_selects_the_default_client_model(
        self, seeded_repo: SQLiteRepository, environ: dict[str, str], model: str
    ) -> None:
        application = ApiApplication.from_env(repo=seeded_repo, environ=environ)
        assert isinstance(application.llm, LiteLLMClient)
        assert application.llm.model == model

    @pytest.mark.parametrize("value", ["not-an-int", "0", "-1"])
    def test_rejects_invalid_token_budget_values(
        self,
        seeded_repo: SQLiteRepository,
        monkeypatch: pytest.MonkeyPatch,
        value: str,
    ) -> None:
        monkeypatch.setenv("METHODOS_TOKEN_BUDGET_TOTAL", value)
        monkeypatch.setenv("METHODOS_TOKEN_BUDGET_INPUT", "40")

        with pytest.raises(ValueError, match="must be a positive integer"):
            ApiApplication.from_env(repo=seeded_repo).build()

    def test_rejects_partial_token_budget_configuration(
        self, seeded_repo: SQLiteRepository, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("METHODOS_TOKEN_BUDGET_TOTAL", "100")
        monkeypatch.delenv("METHODOS_TOKEN_BUDGET_INPUT", raising=False)

        with pytest.raises(ValueError, match="must be set together"):
            ApiApplication.from_env(repo=seeded_repo).build()

    def test_configures_pricing_aware_scoped_budget(
        self, seeded_repo: SQLiteRepository, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("METHODOS_TOKEN_BUDGET_TOTAL", "100")
        monkeypatch.setenv("METHODOS_TOKEN_BUDGET_INPUT", "40")
        monkeypatch.setenv("METHODOS_TOKEN_BUDGET_COST_USD", "0.50")
        monkeypatch.setenv("METHODOS_TOKEN_PRICE_INPUT_PER_1K_USD", "0.50")
        monkeypatch.setenv("METHODOS_TOKEN_PRICE_OUTPUT_PER_1K_USD", "1.00")

        app = ApiApplication.from_env(repo=seeded_repo).build()

        with TestClient(app):
            assert isinstance(app.state.llm.budget, ScopedTokenBudget)

    def test_rejects_partial_pricing_configuration(
        self, seeded_repo: SQLiteRepository, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("METHODOS_TOKEN_BUDGET_TOTAL", "100")
        monkeypatch.setenv("METHODOS_TOKEN_BUDGET_INPUT", "40")
        monkeypatch.setenv("METHODOS_TOKEN_BUDGET_COST_USD", "0.50")
        with pytest.raises(ValueError, match="must be set together"):
            ApiApplication.from_env(repo=seeded_repo).build()

    def test_rejects_durable_budget_for_filesystem(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("METHODOS_TOKEN_BUDGET_TOTAL", "100")
        monkeypatch.setenv("METHODOS_TOKEN_BUDGET_INPUT", "40")

        with pytest.raises(ValueError, match="require PGRAPH_BACKEND=sqlite or postgres"):
            ApiApplication.from_env(repo=FilesystemRepository(root=tmp_path / "files")).build()

    def test_filesystem_repo(self, tmp_path: Path) -> None:

        # Pre-seed a graph in the filesystem repo
        fs_repo = FilesystemRepository(root=tmp_path / "fs_home")
        graph = ProceduralGraph(
            id="fs-g",
            nodes={"a": Node(id="a")},
            terminal_ids={"a"},
        )
        asyncio.run(fs_repo.save_graph(graph))

        scripted_llm = ScriptedLLM()
        app = ApiApplication.from_env(repo=fs_repo, llm=scripted_llm).build()
        with TestClient(app) as client:
            response = client.get("/v1/graphs/fs-g")
            assert response.status_code == 200
            assert response.json()["id"] == "fs-g"

    def test_metrics_survive_a_failing_job_store(
        self, seeded_repo: SQLiteRepository, tmp_path: Path
    ) -> None:
        app = ApiApplication.from_env(
            repo=seeded_repo,
            llm=ScriptedLLM(responses=["x"]),
            evolution_runner=StoreBackedEvolutionRunner(FailingJobStore(tmp_path / "jobs.db")),
        ).build()
        with TestClient(app) as metrics_client:
            assert metrics_client.get("/metrics").status_code == 200

    def test_shared_mode_rejects_filesystem_persistence(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="requires SQLite or Postgres"):
            ApiApplication(
                repo=FilesystemRepository(root=tmp_path / "files"),
                llm=ScriptedLLM(),
                settings=ServiceSettings(environment="production"),
            )

    def test_closes_repository_and_llm_on_shutdown(self, seeded_repo: SQLiteRepository) -> None:
        llm = ClosingLLM()
        app = ApiApplication(repo=seeded_repo, llm=llm, settings=ServiceSettings()).build()
        with TestClient(app) as lifecycle_client:
            assert lifecycle_client.get("/health").status_code == 200
        assert llm.closed

    def test_default_repo_is_built_from_env(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setenv("PGRAPH_HOME", str(tmp_path))
        monkeypatch.delenv("PGRAPH_BACKEND", raising=False)
        scripted_llm = ScriptedLLM()
        app = ApiApplication.from_env(llm=scripted_llm).build()
        # Lifespan has run; we can hit health at minimum.
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200


class TestHealthRoutes(ServiceTestCase):
    def test_health_returns_ok(self, client: TestClient) -> None:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    def test_readiness_returns_ready_when_probe_graph_exists(
        self,
        graph: ProceduralGraph,
    ) -> None:
        repo = RepositoryWithProbe(graph)
        app = ApiApplication.from_env(
            repo=cast(Repository, repo),
            llm=ScriptedLLM(responses=["x"]),
        ).build()
        with TestClient(app) as readiness_client:
            response = readiness_client.get("/ready")
            assert repo.initialized
            assert not repo.closed

        assert response.status_code == 200
        assert response.json() == {"status": "ready"}
        assert repo.closed

    def test_metrics_endpoint_is_available(self, client: TestClient) -> None:
        client.get("/health")
        response = client.get("/metrics")
        assert response.status_code == 200
        assert "python_info" in response.text
        assert "methodos_http_requests_total" in response.text

    def test_metrics_include_store_backed_evolution_queue(
        self,
        seeded_repo: SQLiteRepository,
        tmp_path: Path,
    ) -> None:
        job_store = SQLiteEvolutionJobStore(tmp_path / "jobs.db")
        app = ApiApplication.from_env(
            repo=seeded_repo,
            llm=ScriptedLLM(responses=["x"]),
            evolution_runner=StoreBackedEvolutionRunner(job_store),
        ).build()
        with TestClient(app) as metrics_client:
            response = metrics_client.get("/metrics")
        assert response.status_code == 200
        assert "methodos_evolution_jobs" in response.text
        assert 'state="queued"' in response.text

    def test_metrics_use_an_explicit_job_store_with_a_host_runner(
        self,
        seeded_repo: SQLiteRepository,
        tmp_path: Path,
    ) -> None:
        job_store = SQLiteEvolutionJobStore(tmp_path / "jobs.db")
        for graph_id in ("a", "b", "c"):
            asyncio.run(
                job_store.create_or_get(graph_id=graph_id, k_rounds=1, idempotency_key=None)
            )
        app = ApiApplication(
            repo=seeded_repo,
            llm=ScriptedLLM(responses=["x"]),
            settings=ServiceSettings(),
            evolution_runner=StaticRunner(),
            job_store=job_store,
        ).build()
        with TestClient(app) as metrics_client:
            response = metrics_client.get("/metrics")
        assert 'methodos_evolution_jobs{state="queued"} 3.0' in response.text

    def test_metrics_include_worker_liveness(
        self,
        seeded_repo: SQLiteRepository,
        tmp_path: Path,
    ) -> None:
        job_store = SQLiteEvolutionJobStore(tmp_path / "jobs.db")

        app = ApiApplication.from_env(
            repo=seeded_repo,
            llm=ScriptedLLM(responses=["x"]),
            evolution_worker=EvolutionJobWorker(job_store, NullExecutor()),
        ).build()
        with TestClient(app) as metrics_client:
            response = metrics_client.get("/metrics")
        assert response.status_code == 200
        assert "methodos_evolution_worker" in response.text

    def test_readiness_checks_repository(self, client: TestClient) -> None:
        response = client.get("/ready")
        assert response.status_code == 200
        assert response.json() == {"status": "ready"}

    def test_readiness_returns_503_on_repository_failure(self) -> None:
        app = ApiApplication.from_env(
            repo=cast(Repository, BrokenRepository()),
            llm=ScriptedLLM(responses=["x"]),
        ).build()
        with TestClient(app) as broken_client:
            response = broken_client.get("/ready")
        assert response.status_code == 503
        assert response.json()["code"] == "unavailable"


class TestModels:
    def test_graph_create_request_defaults_to_no_clone(self) -> None:
        assert GraphCreateRequest(id="x").from_graph_id is None

    def test_graph_create_request_forbids_extra_fields(self) -> None:
        with pytest.raises(ValidationError):
            GraphCreateRequest.model_validate({"id": "x", "extra": "bad"})

    def test_response_models_construct(self) -> None:
        assert GuidanceResponse(guidance="x").guidance == "x"
        assert EvolveResponse(detail="not implemented").detail == "not implemented"
        assert HealthResponse(status="ok").status == "ok"

"""The structured log events operators rely on are emitted with their context."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator, MutableMapping
from pathlib import Path
from typing import Any

import pytest
import structlog
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

import methodos.llm.client as client_module
from methodos.domain.schema import ProceduralGraph
from methodos.jobs import EvolutionJob, EvolutionJobWorker, SQLiteEvolutionJobStore
from methodos.llm import (
    BudgetExceededError,
    InMemoryCircuitBreaker,
    InMemoryTokenBudget,
    LiteLLMClient,
    SQLiteCircuitBreaker,
)
from methodos.service import ApiApplication
from methodos.storage import (
    CorruptRecordError,
    FilesystemRepository,
    GraphRevisionConflictError,
    SQLiteRepository,
)
from tests.conftest import ScriptedLLM
from tests.support.base import MethodosTestCase

type LogEntries = list[MutableMapping[str, Any]]


class LogEventTestCase(MethodosTestCase):
    """Captures log entries with bound context merged in."""

    @pytest.fixture
    def logs(self) -> Iterator[LogEntries]:
        """Capture every entry logged during the test, including bound context.

        Yields:
            The captured entries, in emission order.
        """
        with capture_logs(processors=[structlog.contextvars.merge_contextvars]) as entries:
            yield entries

    @staticmethod
    def events(entries: LogEntries, event: str) -> LogEntries:
        """Return the entries named `event`."""
        return [entry for entry in entries if entry["event"] == event]

    @classmethod
    def one(cls, entries: LogEntries, event: str) -> MutableMapping[str, Any]:
        """Return the single entry named `event`."""
        (entry,) = cls.events(entries, event)
        return entry


class TestStorageEvents(LogEventTestCase):
    async def test_graph_lifecycle_events_on_sqlite(self, tmp_path: Path, logs: LogEntries) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "graphs.db")
        await repo.create_graph(ProceduralGraph(id="g1"))
        await repo.save_graph(ProceduralGraph(id="g1"))
        await repo.snapshot("g1", "v1")
        with pytest.raises(GraphRevisionConflictError):
            await repo.save_graph_if_revision(ProceduralGraph(id="g1"), expected_revision=0)
        await repo.restore_snapshot("g1", "v1")

        assert dict(self.one(logs, "graph_created")) == {
            "event": "graph_created",
            "log_level": "info",
            "backend": "sqlite",
            "graph_id": "g1",
            "revision": 0,
        }
        assert self.one(logs, "graph_saved")["revision"] == 1
        assert self.one(logs, "graph_snapshotted")["tag"] == "v1"
        conflict = self.one(logs, "graph_revision_conflict")
        assert conflict["log_level"] == "warning"
        assert (conflict["expected_revision"], conflict["current_revision"]) == (0, 1)
        assert self.one(logs, "graph_restored")["revision"] == 2

    async def test_filesystem_quarantines_corrupt_graphs(
        self, tmp_path: Path, logs: LogEntries
    ) -> None:
        repo = FilesystemRepository(root=tmp_path)
        await repo.create_graph(ProceduralGraph(id="g1"))
        (tmp_path / "graphs" / "g1" / "graph.json").write_text("{not json")
        with pytest.raises(CorruptRecordError, match="quarantined"):
            await repo.load_graph("g1")
        quarantined = self.one(logs, "corrupt_record_quarantined")
        assert quarantined["backend"] == "filesystem"
        assert "corrupt" in quarantined["destination"]

    async def test_backup_verify_and_restore_events(self, tmp_path: Path, logs: LogEntries) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "graphs.db")
        backup = tmp_path / "backup.db"
        restored = tmp_path / "restored.db"
        await repo.backup_to(backup)
        await repo.restore_backup_to(backup, restored)
        assert self.one(logs, "sqlite_backup_created")["path"] == str(backup)
        assert [entry["path"] for entry in self.events(logs, "sqlite_backup_verified")] == [
            str(backup),
            str(restored),
        ]
        assert dict(self.one(logs, "sqlite_backup_restored")) == {
            "event": "sqlite_backup_restored",
            "log_level": "info",
            "source": str(backup),
            "path": str(restored),
        }


class ContextLoggingExecutor:
    """Executor that logs one event while it runs."""

    async def execute(self, job: EvolutionJob) -> None:
        del job
        structlog.get_logger("tests.executor").info("executor_ran")


class FailingExecutor:
    """Executor that always raises."""

    async def execute(self, job: EvolutionJob) -> None:
        del job
        raise RuntimeError("boom")


class TestJobEvents(LogEventTestCase):
    @pytest.fixture
    def store(self, tmp_path: Path) -> SQLiteEvolutionJobStore:
        """Return a fresh SQLite job store."""
        return SQLiteEvolutionJobStore(tmp_path / "jobs.db")

    async def test_successful_job_lifecycle_binds_job_context(
        self, store: SQLiteEvolutionJobStore, logs: LogEntries
    ) -> None:
        job = await store.create_or_get(
            graph_id="g1", k_rounds=1, idempotency_key=None, tenant_id="alpha"
        )
        assert await EvolutionJobWorker(store, ContextLoggingExecutor()).run_once()

        created = self.one(logs, "evolution_job_created")
        assert (created["backend"], created["job_id"], created["tenant_id"]) == (
            "sqlite",
            job.job_id,
            "alpha",
        )
        assert self.one(logs, "evolution_job_claimed")["graph_id"] == "g1"
        assert self.one(logs, "evolution_job_started")["attempt_count"] == 1
        ran = self.one(logs, "executor_ran")
        assert (ran["job_id"], ran["graph_id"], ran["tenant_id"]) == (job.job_id, "g1", "alpha")
        assert self.one(logs, "evolution_job_status_updated")["status"] == "succeeded"
        assert self.one(logs, "evolution_job_succeeded")["job_id"] == job.job_id
        assert structlog.contextvars.get_contextvars() == {}

    async def test_failure_retry_and_expiry_events(
        self, store: SQLiteEvolutionJobStore, logs: LogEntries
    ) -> None:
        await store.create_or_get(graph_id="g1", k_rounds=1, idempotency_key=None)
        worker = EvolutionJobWorker(store, FailingExecutor(), max_attempts=2)
        assert await worker.run_once()
        assert await worker.run_once()
        assert self.one(logs, "evolution_job_retry_scheduled")["attempt_count"] == 1
        failed = self.one(logs, "evolution_job_failed")
        assert (failed["log_level"], failed["attempt_count"]) == ("error", 2)
        assert len(self.events(logs, "evolution_job_execution_failed")) == 2

        await store.create_or_get(graph_id="g2", k_rounds=1, idempotency_key=None)
        await store.claim_next(lease_seconds=0.01)
        await asyncio.sleep(0.02)
        assert await store.recover_expired(max_attempts=3) == 1
        recovered = self.one(logs, "evolution_job_leases_recovered")
        assert (recovered["count"], recovered["max_attempts"]) == (1, 3)

    async def test_lease_renewal_and_heartbeat_events(
        self, store: SQLiteEvolutionJobStore, logs: LogEntries
    ) -> None:
        job = await store.create_or_get(graph_id="g1", k_rounds=1, idempotency_key=None)
        claimed = await store.claim_next(lease_seconds=5)
        assert claimed is not None and claimed.lease_token is not None
        await store.renew_lease(job.job_id, claimed.lease_token, lease_seconds=5)
        renewed = self.one(logs, "evolution_job_lease_renewed")
        assert (renewed["backend"], renewed["job_id"]) == ("sqlite", job.job_id)

        unleased = await store.create_or_get(graph_id="g2", k_rounds=1, idempotency_key=None)
        worker = EvolutionJobWorker(store, ContextLoggingExecutor())
        heartbeat = asyncio.create_task(worker.heartbeat())
        await asyncio.sleep(0)
        await worker.stop_tasks(heartbeat)
        assert self.events(logs, "evolution_worker_heartbeat")
        assert unleased.lease_token is None


class TestLlmEvents(LogEventTestCase):
    async def test_attempt_retry_and_success_events(
        self, monkeypatch: pytest.MonkeyPatch, logs: LogEntries
    ) -> None:
        responses: list[object] = [
            TimeoutError("slow"),
            {
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10},
            },
        ]
        monkeypatch.setattr(
            client_module,
            "litellm",
            ScriptedLitellm(
                responses,
                {"test-model": {"input_cost_per_token": 0.001, "output_cost_per_token": 0.01}},
            ),
        )
        monkeypatch.setattr(asyncio, "sleep", NoSleep())
        client = LiteLLMClient(model="test-model", max_retries=1)
        assert await client.complete(system="s", user="u") == "ok"

        assert [entry["attempt"] for entry in self.events(logs, "llm_attempt_started")] == [1, 2]
        failed = self.one(logs, "llm_attempt_failed")
        assert (failed["error_type"], failed["retryable"]) == ("TimeoutError", True)
        assert self.one(logs, "llm_retry_scheduled")["delay_seconds"] > 0
        succeeded = self.one(logs, "llm_attempt_succeeded")
        assert (succeeded["input_tokens"], succeeded["output_tokens"]) == (100, 10)
        assert succeeded["cost_usd"] == pytest.approx(0.2)

    async def test_budget_reserve_and_exceeded_events(self, logs: LogEntries) -> None:
        budget = InMemoryTokenBudget(max_total_tokens=40, max_input_tokens=20)
        await budget.reserve_async(system="s", user="u", output_tokens=10)
        with pytest.raises(BudgetExceededError):
            await budget.reserve_async(system="s", user="u", output_tokens=30)
        assert self.one(logs, "token_budget_reserved")["consumed_tokens"] == 12
        exceeded = self.one(logs, "token_budget_exceeded")
        assert (exceeded["log_level"], exceeded["limit"], exceeded["backend"]) == (
            "warning",
            "total_tokens",
            "memory",
        )

    async def test_breaker_open_half_open_close_events(
        self, tmp_path: Path, logs: LogEntries
    ) -> None:
        memory = InMemoryCircuitBreaker(failure_threshold=1, recovery_seconds=5.0)
        await memory.record_failure_async()
        memory.opened_at = time.monotonic() - 6.0
        assert await memory.allow_request_async()
        await memory.record_success_async()

        durable = SQLiteCircuitBreaker(
            database_path=tmp_path / "breaker.db", key="k", failure_threshold=1
        )
        await durable.record_failure_async()
        await durable.record_success_async()
        await durable.record_success_async()

        assert [entry["backend"] for entry in self.events(logs, "circuit_breaker_opened")] == [
            "memory",
            "sqlite",
        ]
        assert self.one(logs, "circuit_breaker_half_opened")["backend"] == "memory"
        assert [entry["backend"] for entry in self.events(logs, "circuit_breaker_closed")] == [
            "memory",
            "sqlite",
        ]


class ScriptedLitellm:
    """`litellm` stand-in replaying responses or raising scripted errors."""

    def __init__(self, responses: list[object], model_cost: dict[str, dict[str, float]]) -> None:
        self.responses = responses
        self.model_cost = model_cost

    async def acompletion(self, **kwargs: Any) -> object:
        del kwargs
        outcome = self.responses.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class NoSleep:
    """`asyncio.sleep` stand-in that returns immediately."""

    async def __call__(self, delay: float) -> None:
        del delay


class TestServiceContext(LogEventTestCase):
    def test_request_tenant_and_graph_are_bound(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, logs: LogEntries
    ) -> None:
        monkeypatch.setenv("METHODOS_TENANT_KEYS", "alpha:key-alpha")
        app = ApiApplication.from_env(
            repo=SQLiteRepository(db_path=tmp_path / "service.db"), llm=ScriptedLLM()
        ).build()
        with TestClient(app) as client:
            response = client.get(
                "/v1/graphs/missing",
                headers={"X-API-Key": "key-alpha", "x-request-id": "req-1"},
            )
        assert response.status_code == 404

        not_found = self.one(logs, "graph_not_found")
        assert {
            key: not_found[key] for key in ("request_id", "method", "path", "tenant_id", "graph_id")
        } == {
            "request_id": "req-1",
            "method": "GET",
            "path": "/v1/graphs/missing",
            "tenant_id": "alpha",
            "graph_id": "missing",
        }
        completed = self.one(logs, "http_request_completed")
        assert (completed["tenant_id"], completed["status_code"]) == ("alpha", 404)
        assert structlog.contextvars.get_contextvars() == {}

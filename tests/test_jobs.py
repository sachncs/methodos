"""Tests for durable evolution job stores, workers and the store-backed runner."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from pathlib import Path

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from methodos.jobs import (
    EvolutionJob,
    EvolutionJobCounts,
    EvolutionJobWorker,
    JobIdempotencyConflictError,
    JobLeaseLostError,
    JobNotFoundError,
    JobQuotaExceededError,
    JobRequest,
    JobStore,
    PostgresEvolutionJobStore,
    SQLiteEvolutionJobStore,
    StoreBackedEvolutionRunner,
)
from tests.support.tracing import TracingTestCase


class RecordingExecutor:
    """Executor that records each job id and optionally sets a stop event."""

    def __init__(self, stop_event: asyncio.Event | None = None) -> None:
        self.executed: list[str] = []
        self.stop_event = stop_event

    async def execute(self, job: EvolutionJob) -> None:
        self.executed.append(job.job_id)
        if self.stop_event is not None:
            self.stop_event.set()


class SlowExecutor:
    """Executor that sleeps for `delay` seconds and checks it holds a lease."""

    def __init__(self, delay: float, *, require_lease: bool = False) -> None:
        self.delay = delay
        self.require_lease = require_lease

    async def execute(self, job: EvolutionJob) -> None:
        if self.require_lease:
            assert job.lease_token is not None
        await asyncio.sleep(self.delay)


class RaisingExecutor:
    """Executor that raises `error` for the first `failures` calls."""

    def __init__(self, error: BaseException, *, failures: int = 1_000_000) -> None:
        self.error = error
        self.failures = failures
        self.attempts = 0

    async def execute(self, job: EvolutionJob) -> None:
        del job
        self.attempts += 1
        if self.attempts <= self.failures:
            raise self.error


class LosingStore(SQLiteEvolutionJobStore):
    """Store whose lease renewals always report a lost lease."""

    async def renew_lease(
        self, job_id: str, lease_token: str, *, lease_seconds: float
    ) -> EvolutionJob:
        del job_id, lease_token, lease_seconds
        raise JobLeaseLostError("simulated lease loss")


class FlakyRenewalStore(SQLiteEvolutionJobStore):
    """Store whose first `failures` lease renewals fail with a storage error."""

    def __init__(self, database_path: Path, *, failures: int) -> None:
        super().__init__(database_path)
        self.failures = failures
        self.renewal_calls = 0

    async def renew_lease(
        self, job_id: str, lease_token: str, *, lease_seconds: float
    ) -> EvolutionJob:
        self.renewal_calls += 1
        if self.renewal_calls <= self.failures:
            raise sqlite3.OperationalError("database is locked")
        return await super().renew_lease(job_id, lease_token, lease_seconds=lease_seconds)


class BlockingClaimStore(SQLiteEvolutionJobStore):
    """Store whose claim transaction waits until the test releases it."""

    def __init__(self, database_path: Path, *, error: Exception | None = None) -> None:
        super().__init__(database_path)
        self.error = error
        self.claim_started = threading.Event()
        self.claim_released = threading.Event()

    def claim_next_sync(self, lease_seconds: float) -> EvolutionJob | None:
        self.claim_started.set()
        self.claim_released.wait(5)
        if self.error is not None:
            raise self.error
        return super().claim_next_sync(lease_seconds)


class UnavailableReleaseStore(SQLiteEvolutionJobStore):
    """Store that fails to persist any status transition."""

    async def update(
        self,
        job_id: str,
        *,
        status: str,
        detail: str | None = None,
        lease_token: str | None = None,
    ) -> EvolutionJob:
        del job_id, status, detail, lease_token
        raise OSError("simulated status-store outage")


class FlakyClaimStore(SQLiteEvolutionJobStore):
    """Store whose first `claim_next` call fails with a storage outage."""

    def __init__(self, database_path: Path) -> None:
        super().__init__(database_path)
        self.claim_calls = 0

    async def claim_next(self, *, lease_seconds: float = 300.0) -> EvolutionJob | None:
        self.claim_calls += 1
        if self.claim_calls == 1:
            raise OSError("temporary database outage")
        return await super().claim_next(lease_seconds=lease_seconds)


class JobStoreFixtures:
    """Provides a fresh SQLite job store to inheriting test classes."""

    @pytest.fixture
    def store(self, tmp_path: Path) -> SQLiteEvolutionJobStore:
        """Return a fresh SQLite job store."""
        return SQLiteEvolutionJobStore(tmp_path / "jobs.db")


class TestJobRequest:
    """Validation and fingerprinting of job requests."""

    def test_fingerprint_ignores_key_and_quotas(self) -> None:
        first = JobRequest(graph_id="graph-1", k_rounds=2, idempotency_key="a")
        second = JobRequest(graph_id="graph-1", k_rounds=2, idempotency_key="b", max_active_jobs=3)
        assert first.fingerprint() == second.fingerprint()
        assert (
            first.fingerprint()
            != JobRequest(
                graph_id="graph-1", k_rounds=2, idempotency_key="a", tenant_id="alpha"
            ).fingerprint()
        )

    def test_storage_key_is_tenant_prefixed(self) -> None:
        assert JobRequest(graph_id="g", k_rounds=1, idempotency_key=None).storage_key() is None
        assert JobRequest(graph_id="g", k_rounds=1, idempotency_key="k").storage_key() == "k"
        scoped = JobRequest(graph_id="g", k_rounds=1, idempotency_key="k", tenant_id="t")
        assert scoped.storage_key() == "t:k"


class TestSQLiteEvolutionJobStore(JobStoreFixtures):
    """Persistence, idempotency, quotas and leases of the SQLite store."""

    def test_stores_satisfy_job_store_protocol(self, store: SQLiteEvolutionJobStore) -> None:
        assert isinstance(store, JobStore)
        assert isinstance(PostgresEvolutionJobStore(dsn="postgresql://unused"), JobStore)

    async def test_create_and_update_survive_new_store_instance(
        self,
        store: SQLiteEvolutionJobStore,
    ) -> None:
        created = await store.create_or_get(
            graph_id="graph-1",
            k_rounds=3,
            idempotency_key="retry-1",
        )
        assert created.status == "queued"
        assert created.lease_token is None
        counts = await store.counts()
        assert counts.queued == 1
        assert counts.running == counts.failed == 0
        running = await store.update(created.job_id, status="running", detail="started")
        assert running.detail == "started"

        reopened = SQLiteEvolutionJobStore(store.database_path)
        loaded = await reopened.get(created.job_id)
        assert loaded == running

    async def test_same_key_returns_same_job(self, store: SQLiteEvolutionJobStore) -> None:
        first = await store.create_or_get(
            graph_id="graph-1",
            k_rounds=3,
            idempotency_key="retry-1",
        )
        second = await store.create_or_get(
            graph_id="graph-1",
            k_rounds=3,
            idempotency_key="retry-1",
        )
        assert second == first

    async def test_tenant_ownership_survives_restart_and_scopes_keys(
        self,
        store: SQLiteEvolutionJobStore,
    ) -> None:
        first = await store.create_or_get(
            graph_id="graph-1",
            k_rounds=3,
            idempotency_key="retry-1",
            tenant_id="alpha",
        )
        second = await store.create_or_get(
            graph_id="graph-1",
            k_rounds=3,
            idempotency_key="retry-1",
            tenant_id="beta",
        )
        assert first.tenant_id == "alpha"
        assert second.tenant_id == "beta"
        assert first.job_id != second.job_id

        reopened = SQLiteEvolutionJobStore(store.database_path)
        assert await reopened.get(first.job_id) == first

    async def test_reusing_key_for_different_request_fails(
        self,
        store: SQLiteEvolutionJobStore,
    ) -> None:
        await store.create_or_get(graph_id="graph-1", k_rounds=3, idempotency_key="retry-1")
        with pytest.raises(JobIdempotencyConflictError):
            await store.create_or_get(graph_id="graph-2", k_rounds=3, idempotency_key="retry-1")

    async def test_keyless_requests_are_distinct(self, store: SQLiteEvolutionJobStore) -> None:
        first = await store.create_or_get(graph_id="graph-1", k_rounds=3, idempotency_key=None)
        second = await store.create_or_get(graph_id="graph-1", k_rounds=3, idempotency_key=None)
        assert first.job_id != second.job_id

    async def test_active_job_quota_is_tenant_scoped(self, store: SQLiteEvolutionJobStore) -> None:
        first = await store.create_or_get(
            graph_id="graph-1",
            k_rounds=1,
            idempotency_key=None,
            tenant_id="alpha",
            max_active_jobs=2,
            max_active_jobs_per_graph=1,
        )
        with pytest.raises(JobQuotaExceededError):
            await store.create_or_get(
                graph_id="graph-1",
                k_rounds=1,
                idempotency_key=None,
                tenant_id="alpha",
                max_active_jobs=2,
                max_active_jobs_per_graph=1,
            )
        third = await store.create_or_get(
            graph_id="graph-2",
            k_rounds=1,
            idempotency_key=None,
            tenant_id="alpha",
            max_active_jobs=2,
            max_active_jobs_per_graph=1,
        )
        with pytest.raises(JobQuotaExceededError):
            await store.create_or_get(
                graph_id="graph-3",
                k_rounds=1,
                idempotency_key=None,
                tenant_id="alpha",
                max_active_jobs=2,
            )
        second = await store.create_or_get(
            graph_id="graph-2",
            k_rounds=1,
            idempotency_key=None,
            tenant_id="beta",
            max_active_jobs=1,
            max_active_jobs_per_graph=1,
        )
        assert first.tenant_id == "alpha"
        assert third.tenant_id == "alpha"
        assert second.tenant_id == "beta"

    async def test_invalid_inputs_and_missing_update_fail(
        self,
        store: SQLiteEvolutionJobStore,
    ) -> None:
        with pytest.raises(ValueError):
            await store.create_or_get(graph_id="", k_rounds=1, idempotency_key=None)
        with pytest.raises(ValueError):
            await store.create_or_get(
                graph_id="graph-1",
                k_rounds=1,
                idempotency_key=None,
                max_active_jobs=0,
            )
        with pytest.raises(ValueError):
            await store.create_or_get(
                graph_id="graph-1",
                k_rounds=1,
                idempotency_key=None,
                max_active_jobs_per_graph=0,
            )
        with pytest.raises(ValueError):
            await store.update("missing", status="unknown")
        with pytest.raises(JobNotFoundError):
            await store.update("missing", status="failed")
        with pytest.raises(ValueError):
            await store.get("")
        assert await store.get("missing") is None

    async def test_renew_lease_rejects_stale_owner(self, store: SQLiteEvolutionJobStore) -> None:
        job = await store.create_or_get(graph_id="graph-stale", k_rounds=1, idempotency_key=None)
        claimed = await store.claim_next(lease_seconds=0.05)
        assert claimed is not None
        assert claimed.lease_token is not None
        await asyncio.sleep(0.06)
        await store.recover_expired(max_attempts=3)
        with pytest.raises(JobLeaseLostError):
            await store.renew_lease(job.job_id, claimed.lease_token, lease_seconds=1)

    async def test_renew_lease_extends_owned_lease(self, store: SQLiteEvolutionJobStore) -> None:
        await store.create_or_get(graph_id="graph-renew", k_rounds=1, idempotency_key=None)
        claimed = await store.claim_next(lease_seconds=1)
        assert claimed is not None
        assert claimed.lease_token is not None
        assert claimed.lease_expires_at is not None
        renewed = await store.renew_lease(claimed.job_id, claimed.lease_token, lease_seconds=60)
        assert renewed.lease_expires_at is not None
        assert renewed.lease_expires_at > claimed.lease_expires_at

    async def test_lease_operations_validate_ownership_inputs(
        self, store: SQLiteEvolutionJobStore
    ) -> None:
        job = await store.create_or_get(graph_id="graph-inputs", k_rounds=1, idempotency_key=None)
        claimed = await store.claim_next(lease_seconds=1)
        assert claimed is not None
        assert claimed.lease_token is not None
        with pytest.raises(ValueError):
            await store.renew_lease(job.job_id, "", lease_seconds=1)
        with pytest.raises(ValueError):
            await store.renew_lease(job.job_id, claimed.lease_token, lease_seconds=0)
        await store.update(job.job_id, status="queued", detail="requeued")
        with pytest.raises(JobLeaseLostError):
            await store.update(
                job.job_id,
                status="succeeded",
                lease_token=claimed.lease_token,
            )

    async def test_concurrent_claimers_never_claim_the_same_job(
        self,
        store: SQLiteEvolutionJobStore,
    ) -> None:
        jobs = [
            await store.create_or_get(graph_id=f"graph-{index}", k_rounds=1, idempotency_key=None)
            for index in range(8)
        ]
        claimed = await asyncio.gather(
            *(store.claim_next(lease_seconds=30) for _ in range(len(jobs)))
        )
        claimed_ids = {job.job_id for job in claimed if job is not None}
        assert claimed_ids == {job.job_id for job in jobs}

    async def test_expired_lease_is_recovered(self, store: SQLiteEvolutionJobStore) -> None:
        job = await store.create_or_get(graph_id="graph-1", k_rounds=2, idempotency_key=None)
        claimed = await store.claim_next(lease_seconds=0.01)
        assert claimed is not None
        await asyncio.sleep(0.02)
        assert await store.recover_expired(max_attempts=2) == 1
        recovered = await store.get(job.job_id)
        assert recovered is not None
        assert recovered.status == "queued"

    async def test_expired_lease_reaches_failure_after_attempt_limit(
        self,
        store: SQLiteEvolutionJobStore,
    ) -> None:
        job = await store.create_or_get(graph_id="graph-1", k_rounds=2, idempotency_key=None)
        assert await store.claim_next(lease_seconds=0.01) is not None
        await asyncio.sleep(0.02)
        assert await store.recover_expired(max_attempts=1) == 1
        failed = await store.get(job.job_id)
        assert failed is not None
        assert failed.status == "failed"

    async def test_store_migrates_legacy_job_schema(self, tmp_path: Path) -> None:
        database_path = tmp_path / "legacy.db"
        with sqlite3.connect(database_path) as connection:
            connection.execute(
                "CREATE TABLE evolution_jobs (job_id TEXT PRIMARY KEY, graph_id TEXT NOT NULL, "
                "k_rounds INTEGER NOT NULL, status TEXT NOT NULL, detail TEXT, "
                "idempotency_key TEXT UNIQUE, request_fingerprint TEXT NOT NULL, "
                "created_at REAL NOT NULL, updated_at REAL NOT NULL)"
            )
        migrated = SQLiteEvolutionJobStore(database_path)
        job = await migrated.create_or_get(graph_id="graph-1", k_rounds=1, idempotency_key=None)
        assert job.attempt_count == 0

    async def test_invalid_lease_inputs(self, store: SQLiteEvolutionJobStore) -> None:
        with pytest.raises(ValueError):
            await store.claim_next(lease_seconds=0)
        with pytest.raises(ValueError):
            await store.recover_expired(max_attempts=0)


class TestEvolutionJobWorker(JobStoreFixtures):
    """Claiming, lease renewal, retries and liveness of the worker."""

    async def test_worker_claims_and_completes_a_job(self, store: SQLiteEvolutionJobStore) -> None:
        job = await store.create_or_get(graph_id="graph-1", k_rounds=2, idempotency_key=None)
        executor = RecordingExecutor()
        worker = EvolutionJobWorker(store, executor)
        assert await worker.run_once()
        assert not await worker.run_once()
        assert executor.executed == [job.job_id]
        completed = await store.get(job.job_id)
        assert completed is not None
        assert completed.status == "succeeded"

    async def test_worker_renews_long_running_lease(self, store: SQLiteEvolutionJobStore) -> None:
        job = await store.create_or_get(graph_id="graph-lease", k_rounds=2, idempotency_key=None)
        worker = EvolutionJobWorker(store, SlowExecutor(0.8, require_lease=True), lease_seconds=0.5)
        assert await worker.run_once()
        completed = await store.get(job.job_id)
        assert completed is not None
        assert completed.status == "succeeded"

    async def test_worker_executes_without_a_claimed_lease(
        self, store: SQLiteEvolutionJobStore
    ) -> None:
        job = await store.create_or_get(graph_id="graph-direct", k_rounds=1, idempotency_key=None)
        executor = RecordingExecutor()
        worker = EvolutionJobWorker(store, executor)
        assert not worker.owns_lease(job)
        await worker.execute_with_lease(job)
        assert executor.executed == [job.job_id]

    async def test_worker_refreshes_heartbeat_during_nonleased_execution(
        self, store: SQLiteEvolutionJobStore
    ) -> None:
        job = await store.create_or_get(
            graph_id="graph-heartbeat", k_rounds=1, idempotency_key=None
        )
        worker = EvolutionJobWorker(store, SlowExecutor(0.05))
        execution = asyncio.create_task(worker.execute_with_lease(job))
        await asyncio.sleep(0.01)
        heartbeat = worker.health().last_heartbeat
        await execution
        assert heartbeat is not None
        assert time.time() - heartbeat < 1.0

    async def test_worker_stops_when_lease_is_lost(self, store: SQLiteEvolutionJobStore) -> None:
        await store.create_or_get(graph_id="graph-lost", k_rounds=1, idempotency_key=None)
        losing_store = LosingStore(store.database_path)
        worker = EvolutionJobWorker(losing_store, SlowExecutor(1), lease_seconds=0.03)
        with pytest.raises(JobLeaseLostError):
            await worker.run_once()

    async def test_worker_retries_transient_lease_renewal_errors(self, tmp_path: Path) -> None:
        store = FlakyRenewalStore(tmp_path / "jobs.db", failures=1)
        job = await store.create_or_get(graph_id="graph-flaky", k_rounds=1, idempotency_key=None)
        worker = EvolutionJobWorker(store, SlowExecutor(0.8, require_lease=True), lease_seconds=0.6)
        assert await worker.run_once()
        completed = await store.get(job.job_id)
        assert completed is not None
        assert completed.status == "succeeded"
        assert completed.attempt_count == 1
        assert store.renewal_calls >= 3

    async def test_worker_gives_up_renewal_before_the_lease_expires(self, tmp_path: Path) -> None:
        store = FlakyRenewalStore(tmp_path / "jobs.db", failures=1_000_000)
        await store.create_or_get(graph_id="graph-outage", k_rounds=1, idempotency_key=None)
        worker = EvolutionJobWorker(store, SlowExecutor(5), lease_seconds=0.6)
        started = time.monotonic()
        with pytest.raises(JobLeaseLostError) as raised:
            await worker.run_once()
        assert time.monotonic() - started < 0.6
        assert isinstance(raised.value.__cause__, sqlite3.OperationalError)

    async def test_worker_records_exhausted_failure(
        self,
        store: SQLiteEvolutionJobStore,
    ) -> None:
        failed = await store.create_or_get(graph_id="graph-1", k_rounds=2, idempotency_key=None)
        failing = RaisingExecutor(RuntimeError("boom"))
        assert await EvolutionJobWorker(store, failing, max_attempts=1).run_once()
        failed_record = await store.get(failed.job_id)
        assert failed_record is not None
        assert failed_record.status == "failed"

    async def test_worker_cancellation_requeues_the_job(
        self,
        store: SQLiteEvolutionJobStore,
    ) -> None:
        job = await store.create_or_get(graph_id="graph-2", k_rounds=2, idempotency_key=None)
        worker = EvolutionJobWorker(store, SlowExecutor(5), max_attempts=2, lease_seconds=5)
        running = asyncio.create_task(worker.run_once())
        while (current := await store.get(job.job_id)) is not None and current.status != "running":
            await asyncio.sleep(0.01)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        requeued = await store.get(job.job_id)
        assert requeued is not None
        assert (requeued.status, requeued.lease_token) == ("queued", None)
        assert requeued.detail == "worker cancelled; retrying"
        assert await EvolutionJobWorker(store, RecordingExecutor()).run_once()
        completed = await store.get(job.job_id)
        assert completed is not None
        assert completed.status == "succeeded"

    async def test_cancellation_during_claim_requeues_the_claimed_job(self, tmp_path: Path) -> None:
        store = BlockingClaimStore(tmp_path / "jobs.db")
        job = await store.create_or_get(graph_id="graph-claim", k_rounds=1, idempotency_key=None)
        executor = RecordingExecutor()
        running = asyncio.create_task(EvolutionJobWorker(store, executor).run_once())
        assert await asyncio.to_thread(store.claim_started.wait, 5)
        running.cancel()
        store.claim_released.set()
        with pytest.raises(asyncio.CancelledError):
            await running
        await asyncio.sleep(0.1)
        released = await store.get(job.job_id)
        assert released is not None
        assert (released.status, released.lease_token) == ("queued", None)
        assert executor.executed == []

    async def test_cancellation_during_a_failing_claim_still_cancels(self, tmp_path: Path) -> None:
        store = BlockingClaimStore(tmp_path / "jobs.db", error=OSError("database outage"))
        job = await store.create_or_get(graph_id="graph-claim", k_rounds=1, idempotency_key=None)
        running = asyncio.create_task(EvolutionJobWorker(store, RecordingExecutor()).run_once())
        assert await asyncio.to_thread(store.claim_started.wait, 5)
        running.cancel()
        store.claim_released.set()
        with pytest.raises(asyncio.CancelledError):
            await running
        untouched = await store.get(job.job_id)
        assert untouched is not None
        assert untouched.status == "queued"

    async def test_cancellation_during_an_empty_claim_still_cancels(self, tmp_path: Path) -> None:
        store = BlockingClaimStore(tmp_path / "jobs.db")
        running = asyncio.create_task(EvolutionJobWorker(store, RecordingExecutor()).run_once())
        assert await asyncio.to_thread(store.claim_started.wait, 5)
        running.cancel()
        store.claim_released.set()
        with pytest.raises(asyncio.CancelledError):
            await running
        assert await store.counts() == EvolutionJobCounts(queued=0, running=0, failed=0)

    async def test_worker_cancellation_fails_the_job_after_the_last_attempt(
        self,
        store: SQLiteEvolutionJobStore,
    ) -> None:
        job = await store.create_or_get(graph_id="graph-3", k_rounds=1, idempotency_key=None)
        with pytest.raises(asyncio.CancelledError):
            await EvolutionJobWorker(
                store, RaisingExecutor(asyncio.CancelledError()), max_attempts=1
            ).run_once()
        exhausted = await store.get(job.job_id)
        assert exhausted is not None
        assert exhausted.status == "failed"
        assert exhausted.detail == "worker cancelled; retry limit reached"

    async def test_worker_preserves_cancellation_when_status_update_fails(
        self,
        store: SQLiteEvolutionJobStore,
    ) -> None:
        job = await store.create_or_get(
            graph_id="graph-cancel-outage",
            k_rounds=1,
            idempotency_key=None,
        )
        outage_store = UnavailableReleaseStore(store.database_path)
        worker = EvolutionJobWorker(outage_store, RaisingExecutor(asyncio.CancelledError()))
        with pytest.raises(asyncio.CancelledError):
            await worker.run_once()
        unresolved = await outage_store.get(job.job_id)
        assert unresolved is not None
        assert unresolved.status == "running"

    async def test_worker_retries_before_failing(self, store: SQLiteEvolutionJobStore) -> None:
        job = await store.create_or_get(graph_id="graph-1", k_rounds=2, idempotency_key=None)
        executor = RaisingExecutor(RuntimeError("transient"), failures=1)
        worker = EvolutionJobWorker(store, executor, max_attempts=2)
        assert await worker.run_once()
        queued = await store.get(job.job_id)
        assert queued is not None
        assert queued.status == "queued"
        assert await worker.run_once()
        completed = await store.get(job.job_id)
        assert completed is not None
        assert completed.status == "succeeded"
        assert executor.attempts == 2

    async def test_worker_loop_stops_after_signal(self, store: SQLiteEvolutionJobStore) -> None:
        stop_event = asyncio.Event()
        await store.create_or_get(graph_id="graph-1", k_rounds=2, idempotency_key=None)
        worker = EvolutionJobWorker(store, RecordingExecutor(stop_event))
        await worker.run_forever(stop_event, poll_interval=0.01)
        health = worker.health()
        assert not health.running
        assert health.last_heartbeat is not None
        with pytest.raises(ValueError):
            await EvolutionJobWorker(store, RecordingExecutor()).run_forever(
                asyncio.Event(), poll_interval=0
            )

    async def test_idle_worker_loop_stops_after_signal(
        self, store: SQLiteEvolutionJobStore
    ) -> None:
        idle_stop = asyncio.Event()
        asyncio.get_running_loop().call_later(0.01, idle_stop.set)
        worker = EvolutionJobWorker(store, RecordingExecutor())
        await worker.run_forever(idle_stop, poll_interval=0.001)
        assert not worker.health().running

    async def test_worker_survives_one_storage_failure(self, tmp_path: Path) -> None:
        stop_event = asyncio.Event()
        store = FlakyClaimStore(tmp_path / "jobs.db")
        await store.create_or_get(graph_id="graph-1", k_rounds=1, idempotency_key=None)
        worker = EvolutionJobWorker(store, RecordingExecutor(stop_event))
        await worker.run_forever(stop_event, poll_interval=0.001)
        health = worker.health()
        assert store.claim_calls == 2
        assert health.consecutive_errors == 0
        assert health.last_error is None

    async def test_invalid_worker_configuration(self, store: SQLiteEvolutionJobStore) -> None:
        with pytest.raises(ValueError):
            EvolutionJobWorker(store, RecordingExecutor(), max_attempts=0)
        with pytest.raises(ValueError):
            EvolutionJobWorker(store, RecordingExecutor(), lease_seconds=0)


class TestJobSpans(JobStoreFixtures, TracingTestCase):
    """Job execution and lease renewal are traced with their outcome."""

    async def test_execution_span_records_job_and_outcome(
        self, store: SQLiteEvolutionJobStore, spans: InMemorySpanExporter
    ) -> None:
        job = await store.create_or_get(graph_id="graph-span", k_rounds=1, idempotency_key=None)
        worker = EvolutionJobWorker(store, SlowExecutor(0.05), lease_seconds=0.03)
        assert await worker.run_once()
        (execution,) = self.named(spans, "methodos.job.execute")
        assert dict(execution.attributes or {}) == {
            "methodos.job_id": job.job_id,
            "methodos.graph_id": "graph-span",
            "methodos.job.attempt": 1,
            "methodos.outcome": "succeeded",
        }
        renewals = self.named(spans, "methodos.job.renew_lease")
        assert renewals
        assert all((span.attributes or {})["methodos.job_id"] == job.job_id for span in renewals)

    async def test_failed_and_cancelled_outcomes(
        self, store: SQLiteEvolutionJobStore, spans: InMemorySpanExporter
    ) -> None:
        await store.create_or_get(graph_id="graph-fail", k_rounds=1, idempotency_key=None)
        assert await EvolutionJobWorker(
            store, RaisingExecutor(RuntimeError("boom")), max_attempts=2
        ).run_once()
        await store.create_or_get(graph_id="graph-cancel", k_rounds=1, idempotency_key=None)
        with pytest.raises(asyncio.CancelledError):
            await EvolutionJobWorker(store, RaisingExecutor(asyncio.CancelledError())).run_once()
        outcomes = [
            (span.attributes or {})["methodos.outcome"]
            for span in self.named(spans, "methodos.job.execute")
        ]
        assert outcomes == ["queued", "cancelled"]


class TestStoreBackedEvolutionRunner(JobStoreFixtures):
    """REST-facing runner persisting jobs through the store."""

    async def test_store_backed_runner_round_trip(self, store: SQLiteEvolutionJobStore) -> None:
        runner = StoreBackedEvolutionRunner(store)
        job_id = await runner.start(graph_id="graph-1", k_rounds=2, request_id="request-1")
        same_job_id = await runner.start_idempotent(
            graph_id="graph-2",
            k_rounds=2,
            request_id="request-2",
            idempotency_key="retry-2",
        )
        assert job_id != same_job_id
        status = await runner.status(job_id)
        assert status is not None
        assert status.status == "queued"
        assert await runner.status("missing") is None

    async def test_tenant_status_is_hidden_from_other_tenants(
        self, store: SQLiteEvolutionJobStore
    ) -> None:
        runner = StoreBackedEvolutionRunner(store)
        job_id = await runner.start_idempotent_for_tenant(
            tenant_id="alpha",
            graph_id="graph-1",
            k_rounds=1,
            request_id="request-1",
            idempotency_key="retry-1",
        )
        repeated = await runner.start_idempotent_for_tenant(
            tenant_id="alpha",
            graph_id="graph-1",
            k_rounds=1,
            request_id="request-2",
            idempotency_key="retry-1",
        )
        other = await runner.start_for_tenant(
            tenant_id="beta", graph_id="graph-1", k_rounds=1, request_id="request-3"
        )
        assert repeated == job_id
        owned = await runner.status_for_tenant(tenant_id="alpha", job_id=job_id)
        assert owned is not None
        assert owned.job_id == job_id
        assert await runner.status_for_tenant(tenant_id="beta", job_id=job_id) is None
        assert await runner.status_for_tenant(tenant_id="beta", job_id=other) is not None
        assert await runner.status_for_tenant(tenant_id="beta", job_id="missing") is None

    async def test_invalid_runner_quotas(self, store: SQLiteEvolutionJobStore) -> None:
        with pytest.raises(ValueError):
            StoreBackedEvolutionRunner(store, max_active_jobs=0)
        with pytest.raises(ValueError):
            StoreBackedEvolutionRunner(store, max_active_jobs_per_graph=0)

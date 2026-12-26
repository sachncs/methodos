"""Durable evolution-job records for host-owned queue runners.

The service deliberately does not choose a queue or worker system. This module
provides the persistence port that a host-owned runner can use to make queued
jobs restart-safe and idempotent without keeping state in process memory.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Protocol, runtime_checkable

from methodos.jobs.models import (
    JOB_STATUSES,
    EvolutionJob,
    EvolutionJobCounts,
    EvolutionWorkerHealth,
    JobIdempotencyConflictError,
    JobLeaseLostError,
    JobNotFoundError,
    JobQuotaExceededError,
)
from methodos.jobs.store import (
    EvolutionJobLeaseStore,
    EvolutionJobMetricsStore,
    EvolutionJobStore,
    JobRequest,
    PostgresEvolutionJobStore,
    SQLiteEvolutionJobStore,
)

logger = logging.getLogger(__name__)


@runtime_checkable
class EvolutionJobExecutor(Protocol):
    """Injected environment-specific evolution execution strategy."""

    async def execute(self, job: EvolutionJob) -> None:
        """Execute one claimed job or raise an operational failure."""
        ...


class EvolutionJobWorker:
    """Crash-aware worker that drives jobs from queued to terminal state."""

    def __init__(
        self,
        store: EvolutionJobStore,
        executor: EvolutionJobExecutor,
        *,
        max_attempts: int = 3,
        lease_seconds: float = 300.0,
    ) -> None:
        """Configure a worker with durable storage and an injected executor."""
        if max_attempts <= 0:
            raise ValueError("max_attempts must be positive")
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        self.store = store
        self.executor = executor
        self.max_attempts = max_attempts
        self.lease_seconds = lease_seconds
        self._running = False
        self._last_heartbeat: float | None = None
        self._consecutive_errors = 0
        self._last_error: str | None = None

    def health(self) -> EvolutionWorkerHealth:
        """Return a snapshot suitable for liveness metrics and probes."""
        return EvolutionWorkerHealth(
            running=self._running,
            last_heartbeat=self._last_heartbeat,
            consecutive_errors=self._consecutive_errors,
            last_error=self._last_error,
        )

    async def _renew_until_complete(self, job: EvolutionJob) -> None:
        """Renew one owned lease until execution finishes or ownership is lost."""
        if not isinstance(self.store, EvolutionJobLeaseStore) or not job.lease_token:
            return
        interval = max(0.01, min(1.0, self.lease_seconds / 3))
        while True:
            self._last_heartbeat = time.time()
            await asyncio.sleep(interval)
            self._last_heartbeat = time.time()
            await self.store.renew_lease(
                job.job_id,
                job.lease_token,
                lease_seconds=self.lease_seconds,
            )

    async def _heartbeat_until_complete(self) -> None:
        """Refresh worker liveness while a non-leased executor is running."""
        while True:
            self._last_heartbeat = time.time()
            await asyncio.sleep(1.0)

    async def _execute_with_lease(self, job: EvolutionJob) -> None:
        """Execute a job while fencing and renewing its durable lease."""
        if not isinstance(self.store, EvolutionJobLeaseStore) or not job.lease_token:
            execution_task = asyncio.create_task(self.executor.execute(job))
            heartbeat_task = asyncio.create_task(self._heartbeat_until_complete())
            try:
                await execution_task
            finally:
                if not execution_task.done():
                    execution_task.cancel()
                if not heartbeat_task.done():
                    heartbeat_task.cancel()
                await asyncio.gather(
                    execution_task,
                    heartbeat_task,
                    return_exceptions=True,
                )
            return
        execution_task = asyncio.create_task(self.executor.execute(job))
        renewal_task = asyncio.create_task(self._renew_until_complete(job))
        try:
            done, _ = await asyncio.wait(
                {execution_task, renewal_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if renewal_task in done:
                renewal_task.result()
                raise JobLeaseLostError(f"lease lost for evolution job {job.job_id!r}")
            await execution_task
        finally:
            if not execution_task.done():
                execution_task.cancel()
            if not renewal_task.done():
                renewal_task.cancel()
            await asyncio.gather(execution_task, renewal_task, return_exceptions=True)

    async def run_once(self) -> bool:
        """Claim and execute one job; return `False` when the queue is empty."""
        if isinstance(self.store, EvolutionJobLeaseStore):
            await self.store.recover_expired(max_attempts=self.max_attempts)
        job = await self.store.claim_next(lease_seconds=self.lease_seconds)
        if job is None:
            return False
        try:
            await self._execute_with_lease(job)
        except asyncio.CancelledError:
            try:
                await self.store.update(
                    job.job_id,
                    status="cancelled",
                    detail="worker cancelled",
                    lease_token=job.lease_token,
                )
            except Exception:
                logger.exception(
                    "could not persist cancellation for evolution job %s",
                    job.job_id,
                )
            raise
        except JobLeaseLostError:
            raise
        except Exception:
            if job.attempt_count < self.max_attempts:
                await self.store.update(
                    job.job_id,
                    status="queued",
                    detail="evolution retry scheduled",
                    lease_token=job.lease_token,
                )
            else:
                await self.store.update(
                    job.job_id,
                    status="failed",
                    detail="evolution execution failed",
                    lease_token=job.lease_token,
                )
            return True
        await self.store.update(
            job.job_id,
            status="succeeded",
            detail="evolution completed",
            lease_token=job.lease_token,
        )
        return True

    async def run_forever(
        self,
        stop_event: asyncio.Event,
        *,
        poll_interval: float = 1.0,
    ) -> None:
        """Process jobs until `stop_event` is set or the task is cancelled."""
        if poll_interval <= 0:
            raise ValueError("poll_interval must be positive")
        self._running = True
        try:
            while not stop_event.is_set():
                self._last_heartbeat = time.time()
                try:
                    processed = await self.run_once()
                    self._consecutive_errors = 0
                    self._last_error = None
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self._consecutive_errors += 1
                    self._last_error = type(exc).__name__
                    logger.exception("evolution worker loop failed")
                    processed = False
                if not processed:
                    try:
                        await asyncio.wait_for(stop_event.wait(), timeout=poll_interval)
                    except TimeoutError:
                        continue
        finally:
            self._running = False


class StoreBackedEvolutionRunner:
    """REST runner backed by a durable store and a separate worker process."""

    def __init__(
        self,
        store: EvolutionJobStore,
        *,
        max_active_jobs: int | None = None,
        max_active_jobs_per_graph: int | None = None,
    ) -> None:
        """Configure the runner with a durable job store."""
        if max_active_jobs is not None and max_active_jobs <= 0:
            raise ValueError("max_active_jobs must be positive when configured")
        if max_active_jobs_per_graph is not None and max_active_jobs_per_graph <= 0:
            raise ValueError("max_active_jobs_per_graph must be positive when configured")
        self.store = store
        self.max_active_jobs = max_active_jobs
        self.max_active_jobs_per_graph = max_active_jobs_per_graph

    async def start(self, *, graph_id: str, k_rounds: int, request_id: str) -> str:
        """Persist a job and return its stable identifier."""
        del request_id
        job = await self.store.create_or_get(
            graph_id=graph_id,
            k_rounds=k_rounds,
            idempotency_key=None,
            max_active_jobs=self.max_active_jobs,
            max_active_jobs_per_graph=self.max_active_jobs_per_graph,
        )
        return job.job_id

    async def start_for_tenant(
        self,
        *,
        tenant_id: str,
        graph_id: str,
        k_rounds: int,
        request_id: str,
    ) -> str:
        """Persist a job with durable tenant ownership metadata."""
        del request_id
        job = await self.store.create_or_get(
            graph_id=graph_id,
            k_rounds=k_rounds,
            idempotency_key=None,
            tenant_id=tenant_id,
            max_active_jobs=self.max_active_jobs,
            max_active_jobs_per_graph=self.max_active_jobs_per_graph,
        )
        return job.job_id

    async def start_idempotent(
        self,
        *,
        graph_id: str,
        k_rounds: int,
        request_id: str,
        idempotency_key: str,
    ) -> str:
        """Persist or deduplicate an idempotent REST request."""
        del request_id
        job = await self.store.create_or_get(
            graph_id=graph_id,
            k_rounds=k_rounds,
            idempotency_key=idempotency_key,
            max_active_jobs=self.max_active_jobs,
            max_active_jobs_per_graph=self.max_active_jobs_per_graph,
        )
        return job.job_id

    async def start_idempotent_for_tenant(
        self,
        *,
        tenant_id: str,
        graph_id: str,
        k_rounds: int,
        request_id: str,
        idempotency_key: str,
    ) -> str:
        """Persist or deduplicate a tenant-owned evolution request."""
        del request_id
        job = await self.store.create_or_get(
            graph_id=graph_id,
            k_rounds=k_rounds,
            idempotency_key=idempotency_key,
            tenant_id=tenant_id,
            max_active_jobs=self.max_active_jobs,
            max_active_jobs_per_graph=self.max_active_jobs_per_graph,
        )
        return job.job_id

    async def status(self, job_id: str) -> Any:
        """Adapt a durable record to the service's public status DTO."""
        from methodos.service import EvolutionJobStatus

        job = await self.store.get(job_id)
        if job is None:
            return None
        return EvolutionJobStatus(job_id=job.job_id, status=job.status, detail=job.detail)

    async def status_for_tenant(self, *, tenant_id: str, job_id: str) -> Any:
        """Return status only when the durable job belongs to `tenant_id`."""
        from methodos.service import EvolutionJobStatus

        job = await self.store.get(job_id)
        if job is None or job.tenant_id != tenant_id:
            return None
        return EvolutionJobStatus(job_id=job.job_id, status=job.status, detail=job.detail)


__all__ = [
    "JOB_STATUSES",
    "EvolutionJob",
    "EvolutionJobCounts",
    "EvolutionJobExecutor",
    "EvolutionJobLeaseStore",
    "EvolutionJobMetricsStore",
    "EvolutionJobStore",
    "EvolutionJobWorker",
    "EvolutionWorkerHealth",
    "JobIdempotencyConflictError",
    "JobLeaseLostError",
    "JobNotFoundError",
    "JobQuotaExceededError",
    "JobRequest",
    "PostgresEvolutionJobStore",
    "SQLiteEvolutionJobStore",
    "StoreBackedEvolutionRunner",
]

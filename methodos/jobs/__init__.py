"""Durable evolution-job records for host-owned queue runners.

The service deliberately does not choose a queue or worker system. This module
provides the persistence port that a host-owned runner can use to make queued
jobs restart-safe and idempotent without keeping state in process memory.
"""

from __future__ import annotations

from typing import Any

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
from methodos.jobs.worker import EvolutionJobExecutor, EvolutionJobWorker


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

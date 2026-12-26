"""Durable evolution jobs for host-owned queue runners.

The service deliberately does not choose a queue or worker system. This package
provides the persistence port, worker and REST runner that a host can use to
make queued jobs restart-safe and idempotent without keeping state in memory.
"""

from __future__ import annotations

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
from methodos.jobs.runner import StoreBackedEvolutionRunner
from methodos.jobs.store import (
    EvolutionJobLeaseStore,
    EvolutionJobMetricsStore,
    EvolutionJobStore,
    JobRequest,
    PostgresEvolutionJobStore,
    SQLiteEvolutionJobStore,
)
from methodos.jobs.worker import EvolutionJobExecutor, EvolutionJobWorker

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

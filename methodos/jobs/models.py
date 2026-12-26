"""Value objects and errors shared by evolution-job stores, workers and runners."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from methodos.storage.contracts import StorageComponent

__all__ = [
    "JOB_STATUSES",
    "EvolutionJob",
    "EvolutionJobCounts",
    "EvolutionJobStatus",
    "EvolutionWorkerHealth",
    "JobIdempotencyConflictError",
    "JobLeaseLostError",
    "JobNotFoundError",
    "JobQuotaExceededError",
]

JOB_STATUSES = frozenset({"queued", "running", "succeeded", "failed", "cancelled"})


@dataclass(frozen=True, slots=True, kw_only=True)
class EvolutionJob:
    """Durable state for one evolution request.

    Attributes:
        job_id: Stable identifier assigned at creation.
        graph_id: Graph the evolution runs against.
        k_rounds: Number of evolution rounds requested.
        status: One of `JOB_STATUSES`.
        detail: Human-readable note about the latest transition.
        idempotency_key: Stored (tenant-prefixed) idempotency key, if any.
        request_fingerprint: Hash of the request fields protected by the key.
        created_at: Creation time in seconds since the epoch.
        updated_at: Last transition time in seconds since the epoch.
        attempt_count: Number of times a worker has claimed the job.
        lease_expires_at: Expiry of the current worker lease, if running.
        lease_token: Fencing token of the current worker lease, if running.
        tenant_id: Owning tenant, or `None` for unscoped jobs.
    """

    job_id: str
    graph_id: str
    k_rounds: int
    status: str
    detail: str | None
    idempotency_key: str | None
    request_fingerprint: str
    created_at: float
    updated_at: float
    attempt_count: int
    lease_expires_at: float | None
    lease_token: str | None
    tenant_id: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class EvolutionJobCounts:
    """Low-cardinality queue counts suitable for metrics.

    Attributes:
        queued: Jobs waiting for a worker.
        running: Jobs currently leased by a worker.
        failed: Jobs that reached the terminal failed state.
    """

    queued: int
    running: int
    failed: int

    @classmethod
    def from_status_counts(cls, values: Mapping[str, int]) -> EvolutionJobCounts:
        """Build counts from a `{status: count}` mapping, defaulting to zero.

        Args:
            values: Job counts keyed by status.

        Returns:
            The queued, running and failed counts.
        """
        return cls(
            queued=values.get("queued", 0),
            running=values.get("running", 0),
            failed=values.get("failed", 0),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class EvolutionWorkerHealth:
    """Operational heartbeat state for a supervised worker.

    Attributes:
        running: Whether the worker loop is active.
        last_heartbeat: Time of the most recent heartbeat, if any.
        consecutive_errors: Loop iterations that failed in a row.
        last_error: Exception type name of the latest loop failure.
    """

    running: bool
    last_heartbeat: float | None
    consecutive_errors: int
    last_error: str | None


class EvolutionJobStatus(BaseModel):
    """Public status returned while an evolution job is being processed."""

    model_config = ConfigDict(extra="forbid")
    job_id: str = Field(
        min_length=1, max_length=128, pattern=f"^{StorageComponent.PATTERN.pattern}$"
    )
    status: str = Field(min_length=1, max_length=32)
    detail: str | None = None

    @classmethod
    def from_job(cls, job: EvolutionJob) -> EvolutionJobStatus:
        """Project a durable job record onto its public status.

        Args:
            job: The durable record.

        Returns:
            The job's identifier, status and latest detail.
        """
        return cls(job_id=job.job_id, status=job.status, detail=job.detail)


class JobIdempotencyConflictError(RuntimeError):
    """Raised when a key is reused for a different evolution request."""


class JobQuotaExceededError(RuntimeError):
    """Raised when a tenant has reached its active evolution-job quota."""


class JobNotFoundError(FileNotFoundError):
    """Raised when updating a job that does not exist."""


class JobLeaseLostError(RuntimeError):
    """Raised when a worker no longer owns the job lease."""

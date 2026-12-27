"""Evolution runner capabilities a host can inject into the service.

The service queues evolution through an `EvolutionRunner`. Runners that
deduplicate retried requests implement `IdempotentEvolutionRunner`; runners
that bind jobs to tenants implement `TenantScopedEvolutionRunner`.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from methodos.jobs.models import EvolutionJobStatus

__all__ = [
    "EvolutionRunner",
    "IdempotentEvolutionRunner",
    "TenantScopedEvolutionRunner",
]


@runtime_checkable
class EvolutionRunner(Protocol):
    """Host-owned job launcher for asynchronous evolution."""

    async def start(self, *, graph_id: str, k_rounds: int, request_id: str) -> str:
        """Queue evolution of a graph.

        Args:
            graph_id: Storage id of the graph to evolve.
            k_rounds: Number of evolution rounds requested.
            request_id: Correlation id of the HTTP request.

        Returns:
            A stable job identifier.
        """
        ...

    async def status(self, job_id: str) -> EvolutionJobStatus | None:
        """Return the status of a job.

        Args:
            job_id: Identifier returned by `start`.

        Returns:
            The status, or `None` when the job is unknown.
        """
        ...


@runtime_checkable
class IdempotentEvolutionRunner(EvolutionRunner, Protocol):
    """Evolution runner capability for safe client retries."""

    async def start_idempotent(
        self,
        *,
        graph_id: str,
        k_rounds: int,
        request_id: str,
        idempotency_key: str,
    ) -> str:
        """Queue evolution, deduplicating retries that reuse an idempotency key.

        Args:
            graph_id: Storage id of the graph to evolve.
            k_rounds: Number of evolution rounds requested.
            request_id: Correlation id of the HTTP request.
            idempotency_key: Client-supplied deduplication key.

        Returns:
            The job id; the same id for a repeated key with the same request.

        Raises:
            JobIdempotencyConflictError: When the key was used for a
                different request.
        """
        ...


@runtime_checkable
class TenantScopedEvolutionRunner(EvolutionRunner, Protocol):
    """Runner capability that durably binds jobs and status to a tenant."""

    async def start_for_tenant(
        self,
        *,
        tenant_id: str,
        graph_id: str,
        k_rounds: int,
        request_id: str,
    ) -> str:
        """Queue a job owned by `tenant_id`.

        Args:
            tenant_id: Tenant that owns the job.
            graph_id: Storage id of the graph to evolve.
            k_rounds: Number of evolution rounds requested.
            request_id: Correlation id of the HTTP request.

        Returns:
            A stable job identifier.

        Raises:
            JobQuotaExceededError: When the tenant has too many active jobs.
        """
        ...

    async def start_idempotent_for_tenant(
        self,
        *,
        tenant_id: str,
        graph_id: str,
        k_rounds: int,
        request_id: str,
        idempotency_key: str,
    ) -> str:
        """Queue or deduplicate a tenant-owned job.

        Args:
            tenant_id: Tenant that owns the job.
            graph_id: Storage id of the graph to evolve.
            k_rounds: Number of evolution rounds requested.
            request_id: Correlation id of the HTTP request.
            idempotency_key: Client-supplied deduplication key, scoped to
                the tenant.

        Returns:
            The job id; the same id for a repeated key with the same request.

        Raises:
            JobIdempotencyConflictError: When the key was used for a
                different request.
            JobQuotaExceededError: When the tenant has too many active jobs.
        """
        ...

    async def status_for_tenant(
        self,
        *,
        tenant_id: str,
        job_id: str,
    ) -> EvolutionJobStatus | None:
        """Return the status of a job owned by `tenant_id`.

        Args:
            tenant_id: Tenant making the request.
            job_id: Identifier returned when the job was queued.

        Returns:
            The status, or `None` when the job is unknown or belongs to
            another tenant.
        """
        ...

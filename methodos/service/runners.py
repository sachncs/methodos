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
        """Queue evolution and return a stable job identifier."""
        ...

    async def status(self, job_id: str) -> EvolutionJobStatus | None:
        """Return a job status or `None` when the job is unknown."""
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
        """Return the same job id for repeated keys with the same request."""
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
        """Queue a job owned by `tenant_id`."""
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
        """Queue or deduplicate a tenant-owned job."""
        ...

    async def status_for_tenant(
        self,
        *,
        tenant_id: str,
        job_id: str,
    ) -> EvolutionJobStatus | None:
        """Return status only when the job belongs to `tenant_id`."""
        ...

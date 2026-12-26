"""REST evolution runner that persists jobs for a separate worker process."""

from __future__ import annotations

from typing import TYPE_CHECKING

from methodos.jobs.models import EvolutionJob
from methodos.jobs.store import EvolutionJobStore

if TYPE_CHECKING:
    from methodos.service import EvolutionJobStatus


class StoreBackedEvolutionRunner:
    """REST runner backed by a durable store and a separate worker process.

    Attributes:
        store: Durable job store that receives every request.
        max_active_jobs: Active-job quota per tenant, if enforced.
        max_active_jobs_per_graph: Active-job quota per graph, if enforced.
    """

    def __init__(
        self,
        store: EvolutionJobStore,
        *,
        max_active_jobs: int | None = None,
        max_active_jobs_per_graph: int | None = None,
    ) -> None:
        """Configure the runner with a durable job store.

        Args:
            store: Durable job store that receives every request.
            max_active_jobs: Active-job quota per tenant, if enforced.
            max_active_jobs_per_graph: Active-job quota per graph, if enforced.

        Raises:
            ValueError: If a configured quota is not positive.
        """
        if max_active_jobs is not None and max_active_jobs <= 0:
            raise ValueError("max_active_jobs must be positive when configured")
        if max_active_jobs_per_graph is not None and max_active_jobs_per_graph <= 0:
            raise ValueError("max_active_jobs_per_graph must be positive when configured")
        self.store = store
        self.max_active_jobs = max_active_jobs
        self.max_active_jobs_per_graph = max_active_jobs_per_graph

    async def enqueue(
        self,
        *,
        graph_id: str,
        k_rounds: int,
        idempotency_key: str | None = None,
        tenant_id: str | None = None,
    ) -> str:
        """Persist or deduplicate a job under the configured quotas.

        Args:
            graph_id: Graph the evolution runs against.
            k_rounds: Number of evolution rounds requested.
            idempotency_key: Caller-supplied deduplication key, if any.
            tenant_id: Owning tenant, or `None` for unscoped jobs.

        Returns:
            The stable job identifier.
        """
        job = await self.store.create_or_get(
            graph_id=graph_id,
            k_rounds=k_rounds,
            idempotency_key=idempotency_key,
            tenant_id=tenant_id,
            max_active_jobs=self.max_active_jobs,
            max_active_jobs_per_graph=self.max_active_jobs_per_graph,
        )
        return job.job_id

    async def start(self, *, graph_id: str, k_rounds: int, request_id: str) -> str:
        """Persist a job and return its stable identifier.

        Args:
            graph_id: Graph the evolution runs against.
            k_rounds: Number of evolution rounds requested.
            request_id: Request correlation id (unused by durable storage).

        Returns:
            The stable job identifier.
        """
        del request_id
        return await self.enqueue(graph_id=graph_id, k_rounds=k_rounds)

    async def start_for_tenant(
        self,
        *,
        tenant_id: str,
        graph_id: str,
        k_rounds: int,
        request_id: str,
    ) -> str:
        """Persist a job with durable tenant ownership metadata.

        Args:
            tenant_id: Owning tenant.
            graph_id: Graph the evolution runs against.
            k_rounds: Number of evolution rounds requested.
            request_id: Request correlation id (unused by durable storage).

        Returns:
            The stable job identifier.
        """
        del request_id
        return await self.enqueue(graph_id=graph_id, k_rounds=k_rounds, tenant_id=tenant_id)

    async def start_idempotent(
        self,
        *,
        graph_id: str,
        k_rounds: int,
        request_id: str,
        idempotency_key: str,
    ) -> str:
        """Persist or deduplicate an idempotent REST request.

        Args:
            graph_id: Graph the evolution runs against.
            k_rounds: Number of evolution rounds requested.
            request_id: Request correlation id (unused by durable storage).
            idempotency_key: Caller-supplied deduplication key.

        Returns:
            The stable job identifier.
        """
        del request_id
        return await self.enqueue(
            graph_id=graph_id, k_rounds=k_rounds, idempotency_key=idempotency_key
        )

    async def start_idempotent_for_tenant(
        self,
        *,
        tenant_id: str,
        graph_id: str,
        k_rounds: int,
        request_id: str,
        idempotency_key: str,
    ) -> str:
        """Persist or deduplicate a tenant-owned evolution request.

        Args:
            tenant_id: Owning tenant.
            graph_id: Graph the evolution runs against.
            k_rounds: Number of evolution rounds requested.
            request_id: Request correlation id (unused by durable storage).
            idempotency_key: Caller-supplied deduplication key.

        Returns:
            The stable job identifier.
        """
        del request_id
        return await self.enqueue(
            graph_id=graph_id,
            k_rounds=k_rounds,
            idempotency_key=idempotency_key,
            tenant_id=tenant_id,
        )

    async def status(self, job_id: str) -> EvolutionJobStatus | None:
        """Adapt a durable record to the service's public status DTO.

        Args:
            job_id: Identifier of the job.

        Returns:
            The public status, or `None` when the job is unknown.
        """
        return self.public_status(await self.store.get(job_id))

    async def status_for_tenant(self, *, tenant_id: str, job_id: str) -> EvolutionJobStatus | None:
        """Return status only when the durable job belongs to `tenant_id`.

        Args:
            tenant_id: Tenant that must own the job.
            job_id: Identifier of the job.

        Returns:
            The public status, or `None` when the job is unknown or foreign.
        """
        job = await self.store.get(job_id)
        if job is None or job.tenant_id != tenant_id:
            return None
        return self.public_status(job)

    @staticmethod
    def public_status(job: EvolutionJob | None) -> EvolutionJobStatus | None:
        """Convert a durable record into the service's public status DTO.

        The service module imports this package, so the DTO is imported lazily.

        Args:
            job: The durable record, or `None`.

        Returns:
            The public status, or `None` when `job` is `None`.
        """
        from methodos.service import EvolutionJobStatus

        if job is None:
            return None
        return EvolutionJobStatus(job_id=job.job_id, status=job.status, detail=job.detail)

"""HTTP routes of the service, grouped by resource.

Each route class registers bound-method handlers with `add_api_route`. The
handler names, parameters, response models and docstrings form the
published OpenAPI document (operation ids, summaries and descriptions), so
changing any of them changes the REST contract. The handlers documented only
by the class have no OpenAPI description on purpose.
"""

from __future__ import annotations

import structlog
from fastapi import FastAPI, Header, HTTPException, Request, Response
from opentelemetry import trace
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from methodos.domain.locality import ActionMatcher, NeighborhoodExtractor
from methodos.domain.schema import ProceduralGraph
from methodos.guidance import GuidanceGenerator
from methodos.jobs import (
    EvolutionJobStatus,
    EvolutionJobWorker,
    JobIdempotencyConflictError,
    JobQuotaExceededError,
    JobStore,
)
from methodos.llm import LLMClient
from methodos.service.metrics import EVOLUTION_JOBS, EVOLUTION_WORKER
from methodos.service.models import (
    EvolveRequest,
    EvolveResponse,
    GraphCreateRequest,
    GuidanceRequest,
    GuidanceResponse,
    HealthResponse,
    ReadinessResponse,
    SnapshotResponse,
)
from methodos.service.runners import (
    EvolutionRunner,
    IdempotentEvolutionRunner,
    TenantScopedEvolutionRunner,
)
from methodos.service.security import ApiKeyAuthenticator, RequestValidator
from methodos.storage import (
    GraphAlreadyExistsError,
    GraphRevisionConflictError,
    Repository,
    StorageComponent,
)

__all__ = [
    "EvolutionRoutes",
    "GraphRoutes",
    "HealthRoutes",
    "TenantGraphs",
]

logger = structlog.get_logger(__name__)
repository_tracer = trace.get_tracer("methodos.repository")


class TenantGraphs:
    """Graph access within the authenticated tenant's namespace.

    Attributes:
        repo: The graph repository.
        authenticator: Maps tenants and public ids to storage ids.
    """

    def __init__(self, repo: Repository, authenticator: ApiKeyAuthenticator) -> None:
        """Initialize the accessor.

        Args:
            repo: The graph repository.
            authenticator: Maps tenants and public ids to storage ids.
        """
        self.repo = repo
        self.authenticator = authenticator

    @property
    def backend(self) -> str:
        """Return the repository class name used as a span attribute."""
        return type(self.repo).__name__

    def storage_id(self, request: Request, graph_id: str) -> str:
        """Return the storage id of a public graph id for the request tenant.

        Args:
            request: The current request.
            graph_id: The public graph id.

        Returns:
            The tenant-scoped storage id.
        """
        return self.authenticator.storage_graph_id(
            self.authenticator.request_tenant(request), graph_id
        )

    async def load(self, tenant_id: str, graph_id: str) -> ProceduralGraph:
        """Load a graph from the tenant namespace.

        Args:
            tenant_id: The request tenant.
            graph_id: The public graph id.

        Returns:
            The graph, carrying its public id.

        Raises:
            FileNotFoundError: When the graph does not exist.
        """
        with repository_tracer.start_as_current_span("methodos.repository.load_graph") as span:
            span.set_attribute("methodos.repository.backend", self.backend)
            stored = await self.repo.load_graph(
                self.authenticator.storage_graph_id(tenant_id, graph_id)
            )
        return stored.model_copy(update={"id": graph_id})

    async def create(self, tenant_id: str, graph: ProceduralGraph) -> None:
        """Persist a new graph under the tenant namespace.

        Args:
            tenant_id: The request tenant.
            graph: The graph, carrying its public id.

        Raises:
            GraphAlreadyExistsError: When the id is taken.
        """
        stored = graph.model_copy(
            update={"id": self.authenticator.storage_graph_id(tenant_id, graph.id)}
        )
        with repository_tracer.start_as_current_span("methodos.repository.create_graph") as span:
            span.set_attribute("methodos.repository.backend", self.backend)
            await self.repo.create_graph(stored)
        logger.info("graph_created", tenant_id=tenant_id, graph_id=graph.id)


class HealthRoutes:
    """Liveness, readiness and metrics endpoints.

    Attributes:
        repo: The graph repository probed for readiness.
        evolution_runner: Optional runner whose job store feeds queue gauges.
        evolution_worker: Optional worker whose liveness feeds gauges.
    """

    READINESS_PROBE_ID = "__methodos_readiness_probe__"

    def __init__(
        self,
        repo: Repository,
        *,
        evolution_runner: EvolutionRunner | None = None,
        evolution_worker: EvolutionJobWorker | None = None,
    ) -> None:
        """Initialize the routes.

        Args:
            repo: The graph repository probed for readiness.
            evolution_runner: Optional runner whose job store feeds gauges.
            evolution_worker: Optional worker whose liveness feeds gauges.
        """
        self.repo = repo
        self.evolution_runner = evolution_runner
        self.evolution_worker = evolution_worker

    def register(self, app: FastAPI) -> None:
        """Add the routes to `app`.

        Args:
            app: The application.
        """
        app.add_api_route("/health", self.health, methods=["GET"], response_model=HealthResponse)
        app.add_api_route("/ready", self.ready, methods=["GET"], response_model=ReadinessResponse)
        app.add_api_route("/metrics", self.metrics, methods=["GET"], include_in_schema=False)

    async def health(self) -> HealthResponse:  # noqa: D102 - no OpenAPI description
        return HealthResponse(status="ok")

    async def ready(self) -> ReadinessResponse:
        """Report whether the configured repository can accept traffic."""
        try:
            await self.repo.load_graph(self.READINESS_PROBE_ID)
        except FileNotFoundError:
            return ReadinessResponse(status="ready")
        except Exception as exc:
            logger.exception("readiness_probe_failed", backend=type(self.repo).__name__)
            raise HTTPException(status_code=503, detail="repository unavailable") from exc
        return ReadinessResponse(status="ready")

    async def metrics(self) -> Response:
        """Expose process and client-library metrics for scraping."""
        job_store = getattr(self.evolution_runner, "store", None)
        if isinstance(job_store, JobStore):
            try:
                counts = await job_store.counts()
                EVOLUTION_JOBS.labels("queued").set(counts.queued)
                EVOLUTION_JOBS.labels("running").set(counts.running)
                EVOLUTION_JOBS.labels("failed").set(counts.failed)
            except Exception:
                logger.exception("evolution_job_metrics_failed")
        if self.evolution_worker is not None:
            health = self.evolution_worker.health()
            EVOLUTION_WORKER.labels("running").set(int(health.running))
            EVOLUTION_WORKER.labels("consecutive_errors").set(health.consecutive_errors)
            EVOLUTION_WORKER.labels("last_heartbeat").set(health.last_heartbeat or 0)
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


class GraphRoutes:
    """Graph read, create, guidance, update, rollback and snapshot endpoints.

    Attributes:
        graphs: Tenant-scoped graph access.
        authenticator: Resolves request tenants and enforces roles.
        llm: Client used to generate guidance.
    """

    def __init__(self, graphs: TenantGraphs, llm: LLMClient) -> None:
        """Initialize the routes.

        Args:
            graphs: Tenant-scoped graph access.
            llm: Client used to generate guidance.
        """
        self.graphs = graphs
        self.authenticator = graphs.authenticator
        self.llm = llm

    def register(self, app: FastAPI) -> None:
        """Add the routes to `app`.

        Args:
            app: The application.
        """
        app.add_api_route(
            "/v1/graphs/{graph_id}",
            self.get_graph,
            methods=["GET"],
            response_model=ProceduralGraph,
        )
        app.add_api_route(
            "/v1/graphs",
            self.create_graph,
            methods=["POST"],
            response_model=ProceduralGraph,
            status_code=201,
        )
        app.add_api_route(
            "/v1/graphs/{graph_id}/guidance",
            self.get_guidance,
            methods=["POST"],
            response_model=GuidanceResponse,
        )
        app.add_api_route(
            "/v1/graphs/{graph_id}",
            self.update_graph,
            methods=["PUT"],
            response_model=ProceduralGraph,
        )
        app.add_api_route(
            "/v1/graphs/{graph_id}/rollback/{tag}",
            self.rollback_graph,
            methods=["POST"],
            response_model=ProceduralGraph,
        )
        app.add_api_route(
            "/v1/graphs/{graph_id}/snapshot/{tag}",
            self.snapshot_graph,
            methods=["POST"],
            response_model=SnapshotResponse,
            status_code=201,
        )

    async def get_graph(  # noqa: D102 - no OpenAPI description
        self,
        graph_id: str,
        request: Request,
    ) -> ProceduralGraph:
        RequestValidator.graph_id(graph_id)
        structlog.contextvars.bind_contextvars(graph_id=graph_id)
        self.authenticator.require_role(request, "reader")
        try:
            return await self.graphs.load(self.authenticator.request_tenant(request), graph_id)
        except FileNotFoundError:
            logger.info("graph_not_found", graph_id=graph_id)
            raise HTTPException(status_code=404, detail="graph not found") from None

    async def create_graph(  # noqa: D102 - no OpenAPI description
        self,
        request: GraphCreateRequest,
        http_request: Request,
    ) -> ProceduralGraph:
        self.authenticator.require_role(http_request, "writer")
        structlog.contextvars.bind_contextvars(graph_id=request.id)
        tenant_id = self.authenticator.request_tenant(http_request)
        if request.from_graph_id:
            try:
                base = await self.graphs.load(tenant_id, request.from_graph_id)
            except FileNotFoundError:
                raise HTTPException(status_code=404, detail="source graph not found") from None
            new_graph = base.model_copy(update={"id": request.id})
        else:
            new_graph = ProceduralGraph(id=request.id)
        try:
            await self.graphs.create(tenant_id, new_graph)
        except GraphAlreadyExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return new_graph

    async def get_guidance(  # noqa: D102 - no OpenAPI description
        self,
        graph_id: str,
        request: GuidanceRequest,
        http_request: Request,
    ) -> GuidanceResponse:
        RequestValidator.graph_id(graph_id)
        structlog.contextvars.bind_contextvars(graph_id=graph_id)
        self.authenticator.require_role(http_request, "reader")
        try:
            graph = await self.graphs.load(
                self.authenticator.request_tenant(http_request), graph_id
            )
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="graph not found") from None

        # Match the most recent action to a node; fall back to full graph
        # on miss (paper §3.2).
        last_action = request.trajectory[-1][0] if request.trajectory else "Start"
        node_id = ActionMatcher().match(last_action, graph.nodes)
        sub = (
            NeighborhoodExtractor(hops=request.guidance_hops).extract(graph, node_id)
            if node_id is not None
            else graph
        )
        guidance = await GuidanceGenerator(llm=self.llm, window=request.window).generate(
            graph=sub,
            query=request.query,
            trajectory=request.trajectory,
            budget_scope=f"{self.authenticator.request_tenant(http_request)}:{graph_id}",
        )
        return GuidanceResponse(guidance=guidance)

    async def update_graph(
        self,
        graph_id: str,
        graph: ProceduralGraph,
        http_request: Request,
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> ProceduralGraph:
        """Compare-and-swap a graph using its integer `If-Match` revision."""
        RequestValidator.graph_id(graph_id)
        structlog.contextvars.bind_contextvars(graph_id=graph_id)
        self.authenticator.require_role(http_request, "writer")
        if graph.id != graph_id:
            raise HTTPException(status_code=422, detail="body graph id does not match path")
        expected_revision = RequestValidator.if_match_revision(if_match)
        try:
            stored_graph = graph.model_copy(
                update={"id": self.graphs.storage_id(http_request, graph_id)}
            )
            with repository_tracer.start_as_current_span(
                "methodos.repository.save_graph_if_revision"
            ) as span:
                span.set_attribute("methodos.repository.backend", self.graphs.backend)
                updated = await self.graphs.repo.save_graph_if_revision(
                    stored_graph, expected_revision
                )
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="graph not found") from None
        except GraphRevisionConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        logger.info("graph_updated", graph_id=graph_id, revision=updated.revision)
        return updated.model_copy(update={"id": graph_id})

    async def rollback_graph(
        self,
        graph_id: str,
        tag: str,
        http_request: Request,
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> ProceduralGraph:
        """Restore a named graph snapshot with optimistic concurrency control."""
        RequestValidator.graph_id(graph_id)
        structlog.contextvars.bind_contextvars(graph_id=graph_id)
        self.authenticator.require_role(http_request, "operator")
        expected_revision = RequestValidator.if_match_revision(if_match)
        try:
            restored = await self.graphs.repo.restore_snapshot(
                self.graphs.storage_id(http_request, graph_id),
                tag,
                expected_revision=expected_revision,
            )
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="graph or snapshot not found") from None
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except GraphRevisionConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        logger.info("graph_rolled_back", graph_id=graph_id, tag=tag, revision=restored.revision)
        return restored.model_copy(update={"id": graph_id})

    async def snapshot_graph(
        self,
        graph_id: str,
        tag: str,
        http_request: Request,
        if_match: str | None = Header(default=None, alias="If-Match"),
    ) -> SnapshotResponse:
        """Create an operator-only snapshot guarded by the current revision."""
        RequestValidator.graph_id(graph_id)
        structlog.contextvars.bind_contextvars(graph_id=graph_id)
        self.authenticator.require_role(http_request, "operator")
        try:
            StorageComponent.validate(tag, field="tag")
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        expected_revision = RequestValidator.if_match_revision(if_match)
        try:
            await self.graphs.repo.snapshot_if_revision(
                self.graphs.storage_id(http_request, graph_id),
                tag,
                expected_revision=expected_revision,
            )
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="graph not found") from None
        except GraphRevisionConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        logger.info("graph_snapshotted", graph_id=graph_id, tag=tag, revision=expected_revision)
        return SnapshotResponse(graph_id=graph_id, tag=tag, revision=expected_revision)


class EvolutionRoutes:
    """Evolution job submission and status endpoints.

    Attributes:
        graphs: Tenant-scoped graph access.
        authenticator: Resolves request tenants and enforces roles.
        runner: Host-owned evolution runner, if configured.
    """

    def __init__(self, graphs: TenantGraphs, runner: EvolutionRunner | None = None) -> None:
        """Initialize the routes.

        Args:
            graphs: Tenant-scoped graph access.
            runner: Host-owned evolution runner, if configured.
        """
        self.graphs = graphs
        self.authenticator = graphs.authenticator
        self.runner = runner

    def register(self, app: FastAPI) -> None:
        """Add the routes to `app`.

        Args:
            app: The application.
        """
        app.add_api_route(
            "/v1/evolution/jobs/{job_id}",
            self.evolution_job_status,
            methods=["GET"],
            response_model=EvolutionJobStatus,
        )
        app.add_api_route(
            "/v1/graphs/{graph_id}/evolve",
            self.evolve_graph,
            methods=["POST"],
            response_model=EvolveResponse,
            status_code=202,
        )

    def tenant_runner(self, runner: EvolutionRunner, purpose: str) -> TenantScopedEvolutionRunner:
        """Return `runner` as a tenant-scoped runner.

        Args:
            runner: The configured runner.
            purpose: `jobs` or `status`, used in the error message.

        Returns:
            The runner.

        Raises:
            HTTPException: 501 when the runner cannot scope jobs to tenants.
        """
        if not isinstance(runner, TenantScopedEvolutionRunner):
            raise HTTPException(
                status_code=501,
                detail=f"configured evolution runner does not support tenant-scoped {purpose}",
            )
        return runner

    async def evolution_job_status(
        self,
        job_id: str,
        http_request: Request,
    ) -> EvolutionJobStatus:
        """Return status for a host-owned evolution job."""
        RequestValidator.graph_id(job_id)
        structlog.contextvars.bind_contextvars(job_id=job_id)
        self.authenticator.require_role(http_request, "operator")
        if self.runner is None:
            raise HTTPException(status_code=501, detail="evolution runner is not configured")
        tenant_id = self.authenticator.request_tenant(http_request)
        if self.authenticator.tenant_scoped:
            status = await self.tenant_runner(self.runner, "status").status_for_tenant(
                tenant_id=tenant_id,
                job_id=job_id,
            )
        else:
            status = await self.runner.status(job_id)
        if status is None:
            raise HTTPException(status_code=404, detail="evolution job not found")
        return status

    async def evolve_graph(  # noqa: D102 - no OpenAPI description
        self,
        graph_id: str,
        request: EvolveRequest,
        http_request: Request,
    ) -> EvolveResponse:
        RequestValidator.graph_id(graph_id)
        structlog.contextvars.bind_contextvars(graph_id=graph_id)
        self.authenticator.require_role(http_request, "operator")
        try:
            await self.graphs.load(self.authenticator.request_tenant(http_request), graph_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="graph not found") from None
        if self.runner is None:
            raise HTTPException(
                status_code=501,
                detail=(
                    "Evolution requires an injected host EvolutionRunner; "
                    "use the Python SDK or configure a job runner."
                ),
            )
        request_id: str = getattr(http_request.state, "request_id", "unknown")
        tenant_id = self.authenticator.request_tenant(http_request)
        idempotency_key = RequestValidator.idempotency_key(
            http_request.headers.get("idempotency-key")
        )
        try:
            job_id = await self.start(
                self.runner,
                tenant_id=tenant_id,
                graph_id=graph_id,
                k_rounds=request.k_rounds,
                request_id=request_id,
                idempotency_key=idempotency_key,
            )
        except JobIdempotencyConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except JobQuotaExceededError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        structlog.contextvars.bind_contextvars(job_id=job_id)
        logger.info(
            "evolution_job_queued",
            request_id=request_id,
            tenant_id=tenant_id,
            graph_id=graph_id,
            job_id=job_id,
            k_rounds=request.k_rounds,
        )
        return EvolveResponse(detail="evolution queued", job_id=job_id, status="queued")

    async def start(
        self,
        runner: EvolutionRunner,
        *,
        tenant_id: str,
        graph_id: str,
        k_rounds: int,
        request_id: str,
        idempotency_key: str | None,
    ) -> str:
        """Queue a job through the runner capability the request needs.

        Args:
            runner: The configured runner.
            tenant_id: The request tenant.
            graph_id: The public graph id.
            k_rounds: Evolution rounds.
            request_id: Correlation id.
            idempotency_key: Client retry key, if supplied.

        Returns:
            The job id.

        Raises:
            HTTPException: 501 when the runner lacks a required capability.
        """
        if self.authenticator.tenant_scoped:
            tenant_runner = self.tenant_runner(runner, "jobs")
            if idempotency_key is not None:
                return await tenant_runner.start_idempotent_for_tenant(
                    tenant_id=tenant_id,
                    graph_id=graph_id,
                    k_rounds=k_rounds,
                    request_id=request_id,
                    idempotency_key=idempotency_key,
                )
            return await tenant_runner.start_for_tenant(
                tenant_id=tenant_id,
                graph_id=graph_id,
                k_rounds=k_rounds,
                request_id=request_id,
            )
        if idempotency_key is not None:
            if not isinstance(runner, IdempotentEvolutionRunner):
                raise HTTPException(
                    status_code=501,
                    detail="configured evolution runner does not support idempotency",
                )
            return await runner.start_idempotent(
                graph_id=graph_id,
                k_rounds=k_rounds,
                request_id=request_id,
                idempotency_key=idempotency_key,
            )
        return await runner.start(graph_id=graph_id, k_rounds=k_rounds, request_id=request_id)

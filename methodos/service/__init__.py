"""FastAPI app factory for the `methodos` hosted service.

Engineering notes:
- `create_app(repo, llm)` is the public factory; everything else lives
  inside it (routers, lifespan, dependencies). This is the standard
  FastAPI pattern for testable apps.
- HTTP request/response models live in this module as Pydantic DTOs,
  distinct from the domain models in `methodos.domain.schema`.
- No module-level globals except `app = create_app()` for the uvicorn
  entry point.
- Lifespan wires the configured `repo` and `llm` into `app.state`.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Protocol, cast, runtime_checkable

import structlog
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from opentelemetry import trace
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from methodos import __version__
from methodos.domain.locality import ActionMatcher, NeighborhoodExtractor
from methodos.domain.schema import ProceduralGraph
from methodos.guidance import GuidanceGenerator
from methodos.jobs import (
    EvolutionJobWorker,
    JobIdempotencyConflictError,
    JobQuotaExceededError,
    JobStore,
)
from methodos.llm import (
    LiteLLMClient,
    LLMClient,
)
from methodos.service.budgets import ScopedBudgetFactory
from methodos.service.errors import ErrorResponder
from methodos.service.metrics import EVOLUTION_JOBS, EVOLUTION_WORKER
from methodos.service.middleware import InMemoryRateLimiter, RequestHardeningMiddleware
from methodos.service.security import ApiKeyAuthenticator, RequestValidator
from methodos.service.settings import ServiceSettings, TokenBudgetSettings
from methodos.storage import (
    GraphAlreadyExistsError,
    GraphRevisionConflictError,
    RateLimiter,
    Repository,
    StorageComponent,
    StorageSettings,
)

logger = logging.getLogger(__name__)
structured_logger = structlog.get_logger("methodos.service")
request_tracer = trace.get_tracer("methodos.service")
repository_tracer = trace.get_tracer("methodos.repository")


# ----------------------------------------------------------------------------
# HTTP DTOs (separate from domain models to keep the wire format flexible)
# ----------------------------------------------------------------------------


class GraphCreateRequest(BaseModel):
    """Request body for `POST /v1/graphs`."""

    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1, max_length=128, pattern=RequestValidator.GRAPH_ID_PATTERN)
    from_graph_id: str | None = Field(
        default=None, max_length=128, pattern=RequestValidator.GRAPH_ID_PATTERN
    )


class GuidanceRequest(BaseModel):
    """Request body for `POST /v1/graphs/{graph_id}/guidance`."""

    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=8000)
    trajectory: list[tuple[str, str]] = Field(default_factory=list)
    window: int = Field(default=3, ge=0, le=20)
    guidance_hops: int = Field(default=2, ge=0, le=10)


class GuidanceResponse(BaseModel):
    """Response body for the guidance endpoint."""

    model_config = ConfigDict(extra="forbid")
    guidance: str


class EvolveRequest(BaseModel):
    """Request body for `POST /v1/graphs/{graph_id}/evolve`.

    Evolution is queued through an injected host-owned EvolutionRunner. The
    default app has no runner and fails closed; production hosts must provide
    a durable job implementation.
    """

    model_config = ConfigDict(extra="forbid")
    k_rounds: int = Field(default=10, ge=1, le=100)


class EvolveResponse(BaseModel):
    """Response body for an accepted or unavailable evolution request."""

    model_config = ConfigDict(extra="forbid")
    detail: str
    job_id: str | None = None
    status: str | None = None


class SnapshotResponse(BaseModel):
    """Response returned after an operator creates a guarded snapshot."""

    model_config = ConfigDict(extra="forbid")
    graph_id: str
    tag: str
    revision: int = Field(ge=0)


class EvolutionJobStatus(BaseModel):
    """Public status returned while an evolution job is being processed."""

    model_config = ConfigDict(extra="forbid")
    job_id: str = Field(min_length=1, max_length=128, pattern=RequestValidator.GRAPH_ID_PATTERN)
    status: str = Field(min_length=1, max_length=32)
    detail: str | None = None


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


class HealthResponse(BaseModel):
    """Response body for `GET /health`."""

    model_config = ConfigDict(extra="forbid")
    status: str


class ReadinessResponse(BaseModel):
    """Response body for `GET /ready`."""

    model_config = ConfigDict(extra="forbid")
    status: str


class ErrorResponse(BaseModel):
    """Stable error envelope returned by every API failure."""

    model_config = ConfigDict(extra="forbid")
    detail: str | list[dict[str, object]]
    code: str
    request_id: str


# ----------------------------------------------------------------------------
# App factory
# ----------------------------------------------------------------------------


def create_app(
    *,
    repo: Repository | None = None,
    llm: LLMClient | None = None,
    evolution_runner: EvolutionRunner | None = None,
    evolution_worker: EvolutionJobWorker | None = None,
) -> FastAPI:
    """Build a FastAPI app wired to the given (or default-built) backend.

    Args:
        repo: Repository implementation. Defaults to `StorageSettings.from_env().open()`
            which selects based on environment variables.
        llm: LLMClient implementation. Defaults to LiteLLMClient with
            model `gpt-4o-mini` (override via `OPENAI_API_KEY` env var).
        evolution_runner: optional host-owned evolution job launcher.
        evolution_worker: optional supervised worker whose liveness is exported
            through `/metrics`.
    """
    backend_repo: Repository = repo if repo is not None else StorageSettings.from_env().open()
    scoped_budget = (
        ScopedBudgetFactory.scoped_budget(TokenBudgetSettings.from_env(), backend_repo)
        if llm is None
        else None
    )
    backend_llm: LLMClient = (
        llm
        if llm is not None
        else LiteLLMClient(
            model="gpt-4o-mini",
            budget=scoped_budget,
        )
    )
    settings = ServiceSettings.from_env()
    RequestValidator.shared_persistence(settings.environment, backend_repo)
    authenticator = ApiKeyAuthenticator(
        api_keys=settings.api_keys,
        tenant_keys=settings.tenant_keys,
        tenant_id=settings.tenant_id,
        roles=settings.api_key_roles,
    )
    tenant_keys = settings.tenant_keys

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.repo = backend_repo
        app.state.llm = backend_llm
        initialize = getattr(backend_repo, "initialize", None)
        close = getattr(backend_repo, "close", None)
        close_llm = getattr(backend_llm, "close", None)
        if initialize is not None:
            await initialize()
        logger.info("methodos service started")
        try:
            yield
        finally:
            if close_llm is not None:
                await close_llm()
            if close is not None:
                await close()
            logger.info("methodos service stopped")

    app = FastAPI(title="methodos", version=__version__, lifespan=lifespan)

    errors = ErrorResponder()
    errors.install(app)

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST", "PUT"],
            allow_headers=[
                "content-type",
                "if-match",
                "idempotency-key",
                "x-api-key",
                "x-request-id",
                "x-tenant-id",
            ],
        )

    app.add_middleware(
        RequestHardeningMiddleware,
        authenticator=authenticator,
        rate_limiter=(
            backend_repo if isinstance(backend_repo, RateLimiter) else InMemoryRateLimiter()
        ),
        errors=errors,
        rate_limit_per_minute=settings.rate_limit_per_minute,
        max_body_bytes=settings.max_body_bytes,
        body_read_timeout_seconds=settings.body_read_timeout_seconds,
    )

    def get_repo() -> Repository:
        repo: Repository = app.state.repo
        return repo

    def get_llm() -> LLMClient:
        llm: LLMClient = app.state.llm
        return llm

    async def load_scoped_graph(repo: Repository, tenant_id: str, graph_id: str) -> ProceduralGraph:
        """Load a graph from the authenticated tenant namespace."""
        with repository_tracer.start_as_current_span("methodos.repository.load_graph") as span:
            span.set_attribute("methodos.repository.backend", type(repo).__name__)
            stored = await repo.load_graph(authenticator.storage_graph_id(tenant_id, graph_id))
        return stored.model_copy(update={"id": graph_id})

    async def create_scoped_graph(repo: Repository, tenant_id: str, graph: ProceduralGraph) -> None:
        """Persist a graph under the authenticated tenant namespace."""
        stored = graph.model_copy(
            update={"id": authenticator.storage_graph_id(tenant_id, graph.id)}
        )
        with repository_tracer.start_as_current_span("methodos.repository.create_graph") as span:
            span.set_attribute("methodos.repository.backend", type(repo).__name__)
            await repo.create_graph(stored)

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.get("/ready", response_model=ReadinessResponse)
    async def ready(repo: Repository = Depends(get_repo)) -> ReadinessResponse:
        """Report whether the configured repository can accept traffic."""
        try:
            await repo.load_graph("__methodos_readiness_probe__")
        except FileNotFoundError:
            return ReadinessResponse(status="ready")
        except Exception as exc:
            logger.exception("repository readiness probe failed: %s", exc)
            raise HTTPException(status_code=503, detail="repository unavailable") from exc
        return ReadinessResponse(status="ready")

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        """Expose process and client-library metrics for scraping."""
        job_store = getattr(evolution_runner, "store", None)
        if isinstance(job_store, JobStore):
            try:
                counts = await job_store.counts()
                EVOLUTION_JOBS.labels("queued").set(counts.queued)
                EVOLUTION_JOBS.labels("running").set(counts.running)
                EVOLUTION_JOBS.labels("failed").set(counts.failed)
            except Exception:
                logger.exception("evolution job metrics probe failed")
        if evolution_worker is not None:
            health = evolution_worker.health()
            EVOLUTION_WORKER.labels("running").set(int(health.running))
            EVOLUTION_WORKER.labels("consecutive_errors").set(health.consecutive_errors)
            EVOLUTION_WORKER.labels("last_heartbeat").set(health.last_heartbeat or 0)
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/graphs/{graph_id}", response_model=ProceduralGraph)
    async def get_graph(
        graph_id: str,
        request: Request,
        repo: Repository = Depends(get_repo),
    ) -> ProceduralGraph:
        RequestValidator.graph_id(graph_id)
        authenticator.require_role(request, "reader")
        try:
            return await load_scoped_graph(repo, authenticator.request_tenant(request), graph_id)
        except FileNotFoundError:
            logger.info("graph not found: %s", graph_id)
            raise HTTPException(status_code=404, detail="graph not found") from None

    @app.post("/v1/graphs", response_model=ProceduralGraph, status_code=201)
    async def create_graph(
        request: GraphCreateRequest,
        http_request: Request,
        repo: Repository = Depends(get_repo),
    ) -> ProceduralGraph:
        authenticator.require_role(http_request, "writer")
        tenant_id = authenticator.request_tenant(http_request)
        if request.from_graph_id:
            try:
                base = await load_scoped_graph(repo, tenant_id, request.from_graph_id)
            except FileNotFoundError:
                raise HTTPException(status_code=404, detail="source graph not found") from None
            new_graph = base.model_copy(update={"id": request.id})
        else:
            new_graph = ProceduralGraph(id=request.id)
        try:
            await create_scoped_graph(repo, tenant_id, new_graph)
        except GraphAlreadyExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return new_graph

    @app.post(
        "/v1/graphs/{graph_id}/guidance",
        response_model=GuidanceResponse,
    )
    async def get_guidance(
        graph_id: str,
        request: GuidanceRequest,
        http_request: Request,
        repo: Repository = Depends(get_repo),
        llm: LLMClient = Depends(get_llm),
    ) -> GuidanceResponse:
        RequestValidator.graph_id(graph_id)
        authenticator.require_role(http_request, "reader")
        try:
            graph = await load_scoped_graph(
                repo, authenticator.request_tenant(http_request), graph_id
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

        steps = request.trajectory
        guidance = await GuidanceGenerator(llm=llm, window=request.window).generate(
            graph=sub,
            query=request.query,
            trajectory=steps,
            budget_scope=f"{authenticator.request_tenant(http_request)}:{graph_id}",
        )
        return GuidanceResponse(guidance=guidance)

    @app.put("/v1/graphs/{graph_id}", response_model=ProceduralGraph)
    async def update_graph(
        graph_id: str,
        graph: ProceduralGraph,
        http_request: Request,
        if_match: str | None = Header(default=None, alias="If-Match"),
        repo: Repository = Depends(get_repo),
    ) -> ProceduralGraph:
        """Compare-and-swap a graph using its integer `If-Match` revision."""
        RequestValidator.graph_id(graph_id)
        authenticator.require_role(http_request, "writer")
        if graph.id != graph_id:
            raise HTTPException(status_code=422, detail="body graph id does not match path")
        expected_revision = RequestValidator.if_match_revision(if_match)
        try:
            stored_graph = graph.model_copy(
                update={
                    "id": authenticator.storage_graph_id(
                        authenticator.request_tenant(http_request), graph_id
                    )
                }
            )
            with repository_tracer.start_as_current_span(
                "methodos.repository.save_graph_if_revision"
            ) as span:
                span.set_attribute("methodos.repository.backend", type(repo).__name__)
                updated = await repo.save_graph_if_revision(stored_graph, expected_revision)
            return updated.model_copy(update={"id": graph_id})
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="graph not found") from None
        except GraphRevisionConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/v1/graphs/{graph_id}/rollback/{tag}", response_model=ProceduralGraph)
    async def rollback_graph(
        graph_id: str,
        tag: str,
        http_request: Request,
        if_match: str | None = Header(default=None, alias="If-Match"),
        repo: Repository = Depends(get_repo),
    ) -> ProceduralGraph:
        """Restore a named graph snapshot with optimistic concurrency control."""
        RequestValidator.graph_id(graph_id)
        authenticator.require_role(http_request, "operator")
        expected_revision = RequestValidator.if_match_revision(if_match)
        try:
            restored = await repo.restore_snapshot(
                authenticator.storage_graph_id(
                    authenticator.request_tenant(http_request), graph_id
                ),
                tag,
                expected_revision=expected_revision,
            )
            return restored.model_copy(update={"id": graph_id})
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="graph or snapshot not found") from None
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except GraphRevisionConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post(
        "/v1/graphs/{graph_id}/snapshot/{tag}",
        response_model=SnapshotResponse,
        status_code=201,
    )
    async def snapshot_graph(
        graph_id: str,
        tag: str,
        http_request: Request,
        if_match: str | None = Header(default=None, alias="If-Match"),
        repo: Repository = Depends(get_repo),
    ) -> SnapshotResponse:
        """Create an operator-only snapshot guarded by the current revision."""
        RequestValidator.graph_id(graph_id)
        authenticator.require_role(http_request, "operator")
        try:
            StorageComponent.validate(tag, field="tag")
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        expected_revision = RequestValidator.if_match_revision(if_match)
        try:
            await repo.snapshot_if_revision(
                authenticator.storage_graph_id(
                    authenticator.request_tenant(http_request), graph_id
                ),
                tag,
                expected_revision=expected_revision,
            )
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="graph not found") from None
        except GraphRevisionConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return SnapshotResponse(graph_id=graph_id, tag=tag, revision=expected_revision)

    @app.get("/v1/evolution/jobs/{job_id}", response_model=EvolutionJobStatus)
    async def evolution_job_status(
        job_id: str,
        http_request: Request,
    ) -> EvolutionJobStatus:
        """Return status for a host-owned evolution job."""
        RequestValidator.graph_id(job_id)
        authenticator.require_role(http_request, "operator")
        if evolution_runner is None:
            raise HTTPException(status_code=501, detail="evolution runner is not configured")
        tenant_id = authenticator.request_tenant(http_request)
        if tenant_keys:
            if not isinstance(evolution_runner, TenantScopedEvolutionRunner):
                raise HTTPException(
                    status_code=501,
                    detail="configured evolution runner does not support tenant-scoped status",
                )
            status = await evolution_runner.status_for_tenant(
                tenant_id=tenant_id,
                job_id=job_id,
            )
        else:
            status = await evolution_runner.status(job_id)
        if status is None:
            raise HTTPException(status_code=404, detail="evolution job not found")
        return status

    @app.post(
        "/v1/graphs/{graph_id}/evolve",
        response_model=EvolveResponse,
        status_code=202,
    )
    async def evolve_graph(
        graph_id: str,
        request: EvolveRequest,
        http_request: Request,
        repo: Repository = Depends(get_repo),
    ) -> EvolveResponse:
        RequestValidator.graph_id(graph_id)
        authenticator.require_role(http_request, "operator")
        try:
            await load_scoped_graph(repo, authenticator.request_tenant(http_request), graph_id)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="graph not found") from None
        del repo
        if evolution_runner is None:
            raise HTTPException(
                status_code=501,
                detail=(
                    "Evolution requires an injected host EvolutionRunner; "
                    "use the Python SDK or configure a job runner."
                ),
            )
        request_id = getattr(http_request.state, "request_id", "unknown")
        tenant_id = authenticator.request_tenant(http_request)
        idempotency_key = RequestValidator.idempotency_key(
            http_request.headers.get("idempotency-key")
        )
        try:
            tenant_runner: TenantScopedEvolutionRunner | None = None
            if tenant_keys and not isinstance(evolution_runner, TenantScopedEvolutionRunner):
                raise HTTPException(
                    status_code=501,
                    detail="configured evolution runner does not support tenant-scoped jobs",
                )
            if tenant_keys:
                tenant_runner = cast(TenantScopedEvolutionRunner, evolution_runner)
            if idempotency_key is not None:
                if tenant_runner is not None:
                    job_id = await tenant_runner.start_idempotent_for_tenant(
                        tenant_id=tenant_id,
                        graph_id=graph_id,
                        k_rounds=request.k_rounds,
                        request_id=request_id,
                        idempotency_key=idempotency_key,
                    )
                elif not isinstance(evolution_runner, IdempotentEvolutionRunner):
                    raise HTTPException(
                        status_code=501,
                        detail="configured evolution runner does not support idempotency",
                    )
                else:
                    job_id = await evolution_runner.start_idempotent(
                        graph_id=graph_id,
                        k_rounds=request.k_rounds,
                        request_id=request_id,
                        idempotency_key=idempotency_key,
                    )
            else:
                if tenant_runner is not None:
                    job_id = await tenant_runner.start_for_tenant(
                        tenant_id=tenant_id,
                        graph_id=graph_id,
                        k_rounds=request.k_rounds,
                        request_id=request_id,
                    )
                else:
                    job_id = await evolution_runner.start(
                        graph_id=graph_id,
                        k_rounds=request.k_rounds,
                        request_id=request_id,
                    )
        except JobIdempotencyConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except JobQuotaExceededError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        return EvolveResponse(detail="evolution queued", job_id=job_id, status="queued")

    return app


# Module-level app for `uvicorn methodos.service:app`.
app = create_app()


__all__ = [
    "ErrorResponse",
    "EvolutionJobStatus",
    "EvolutionRunner",
    "EvolveRequest",
    "EvolveResponse",
    "GraphCreateRequest",
    "GuidanceRequest",
    "GuidanceResponse",
    "HealthResponse",
    "IdempotentEvolutionRunner",
    "ReadinessResponse",
    "SnapshotResponse",
    "TenantScopedEvolutionRunner",
    "app",
    "create_app",
]

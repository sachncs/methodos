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

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from methodos import __version__
from methodos.jobs import EvolutionJobWorker
from methodos.llm import LiteLLMClient, LLMClient
from methodos.service.budgets import ScopedBudgetFactory
from methodos.service.errors import ErrorResponder
from methodos.service.middleware import InMemoryRateLimiter, RequestHardeningMiddleware
from methodos.service.models import (
    ErrorResponse,
    EvolutionJobStatus,
    EvolveRequest,
    EvolveResponse,
    GraphCreateRequest,
    GuidanceRequest,
    GuidanceResponse,
    HealthResponse,
    ReadinessResponse,
    SnapshotResponse,
)
from methodos.service.routes import EvolutionRoutes, GraphRoutes, HealthRoutes, TenantGraphs
from methodos.service.runners import (
    EvolutionRunner,
    IdempotentEvolutionRunner,
    TenantScopedEvolutionRunner,
)
from methodos.service.security import ApiKeyAuthenticator, RequestValidator
from methodos.service.settings import ServiceSettings, TokenBudgetSettings
from methodos.storage import RateLimiter, Repository, StorageSettings

logger = logging.getLogger(__name__)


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

    graphs = TenantGraphs(backend_repo, authenticator)
    HealthRoutes(
        backend_repo, evolution_runner=evolution_runner, evolution_worker=evolution_worker
    ).register(app)
    GraphRoutes(graphs, backend_llm).register(app)
    EvolutionRoutes(graphs, evolution_runner).register(app)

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

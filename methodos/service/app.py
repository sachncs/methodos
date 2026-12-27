"""Assembly of the FastAPI application.

`ApiApplication` wires a repository, an LLM client and validated settings
into a FastAPI app: exception handlers, the request-hardening middleware
wrapped by CORS, and the route classes. `ApiApplication.from_env()` builds the
default backends from environment variables.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from methodos import __version__
from methodos.jobs import EvolutionJobWorker, JobStore, StoreBackedEvolutionRunner
from methodos.llm import LiteLLMClient, LLMClient
from methodos.service.budgets import ScopedBudgetFactory
from methodos.service.errors import ErrorResponder
from methodos.service.middleware import InMemoryRateLimiter, RequestHardeningMiddleware
from methodos.service.routes import EvolutionRoutes, GraphRoutes, HealthRoutes, TenantGraphs
from methodos.service.runners import EvolutionRunner
from methodos.service.security import ApiKeyAuthenticator, RequestValidator
from methodos.service.settings import EnvironmentReader, ServiceSettings, TokenBudgetSettings
from methodos.storage import RateLimiter, Repository, StorageSettings

__all__ = [
    "ApiApplication",
]

logger = structlog.get_logger(__name__)


class ApiApplication:
    """The methodos REST service.

    Attributes:
        repo: Graph repository.
        llm: Client used to generate guidance.
        settings: Validated service settings.
        evolution_runner: Host-owned evolution job launcher, if any.
        evolution_worker: Supervised worker whose liveness `/metrics` exports.
        job_store: Job store whose queue counts `/metrics` exports, if any.
        authenticator: Resolves request tenants and roles.
        errors: Builds the error envelope.
        rate_limiter: The repository when it shares rate limits across
            processes, else a process-local limiter.
        DEFAULT_MODEL: Model of the default LiteLLM client.
        MODEL_VARIABLE: Variable that overrides `DEFAULT_MODEL` in `from_env`.
        CORS_METHODS: Methods allowed for browser origins.
        CORS_HEADERS: Request headers allowed for browser origins.
    """

    DEFAULT_MODEL = "gpt-4o-mini"
    MODEL_VARIABLE = "METHODOS_LLM_MODEL"
    CORS_METHODS = ("GET", "POST", "PUT")
    CORS_HEADERS = (
        "content-type",
        "if-match",
        "idempotency-key",
        "x-api-key",
        "x-request-id",
        "x-tenant-id",
    )

    def __init__(
        self,
        *,
        repo: Repository,
        llm: LLMClient,
        settings: ServiceSettings,
        evolution_runner: EvolutionRunner | None = None,
        evolution_worker: EvolutionJobWorker | None = None,
        job_store: JobStore | None = None,
    ) -> None:
        """Wire the service components.

        Args:
            repo: Graph repository.
            llm: Client used to generate guidance.
            settings: Validated service settings.
            evolution_runner: Optional host-owned evolution job launcher.
            evolution_worker: Optional supervised worker whose liveness is
                exported through `/metrics`.
            job_store: Optional job store whose queue counts are exported
                through `/metrics`; defaults to the store of a
                `StoreBackedEvolutionRunner`.

        Raises:
            ValueError: When a shared runtime mode uses process-local
                persistence.
        """
        RequestValidator.shared_persistence(settings.environment, repo)
        self.repo = repo
        self.llm = llm
        self.settings = settings
        self.evolution_runner = evolution_runner
        self.evolution_worker = evolution_worker
        self.job_store = (
            evolution_runner.store
            if job_store is None and isinstance(evolution_runner, StoreBackedEvolutionRunner)
            else job_store
        )
        self.authenticator = ApiKeyAuthenticator(
            api_keys=settings.api_keys,
            tenant_keys=settings.tenant_keys,
            tenant_id=settings.tenant_id,
            roles=settings.api_key_roles,
        )
        self.errors = ErrorResponder()
        self.rate_limiter: RateLimiter = (
            repo if isinstance(repo, RateLimiter) else InMemoryRateLimiter()
        )

    @classmethod
    def from_env(
        cls,
        *,
        repo: Repository | None = None,
        llm: LLMClient | None = None,
        evolution_runner: EvolutionRunner | None = None,
        evolution_worker: EvolutionJobWorker | None = None,
        job_store: JobStore | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> ApiApplication:
        """Build the service from environment variables.

        Args:
            repo: Graph repository; defaults to `StorageSettings.from_env().open()`.
            llm: LLM client; defaults to a LiteLLM client for the model named
                by `METHODOS_LLM_MODEL` (`DEFAULT_MODEL` when unset or blank)
                with the durable token budget from `TokenBudgetSettings`.
            evolution_runner: Optional host-owned evolution job launcher.
            evolution_worker: Optional supervised worker whose liveness is
                exported through `/metrics`.
            job_store: Optional job store whose queue counts are exported
                through `/metrics`.
            environ: Variables to read; defaults to `os.environ`.

        Returns:
            The configured service.

        Raises:
            ValueError: When a variable is malformed or unsafe for the
                runtime mode.
        """
        backend_repo = repo if repo is not None else StorageSettings.from_env(environ).open()
        backend_llm = (
            llm
            if llm is not None
            else LiteLLMClient(
                model=EnvironmentReader.of(environ).text(cls.MODEL_VARIABLE) or cls.DEFAULT_MODEL,
                budget=ScopedBudgetFactory.scoped_budget(
                    TokenBudgetSettings.from_env(environ), backend_repo
                ),
            )
        )
        return cls(
            repo=backend_repo,
            llm=backend_llm,
            settings=ServiceSettings.from_env(environ),
            evolution_runner=evolution_runner,
            evolution_worker=evolution_worker,
            job_store=job_store,
        )

    def build(self) -> FastAPI:
        """Return a new FastAPI application serving this service.

        Returns:
            The application.
        """
        app = FastAPI(title="methodos", version=__version__, lifespan=self.lifespan)
        self.errors.install(app)
        app.add_middleware(
            RequestHardeningMiddleware,
            authenticator=self.authenticator,
            rate_limiter=self.rate_limiter,
            errors=self.errors,
            rate_limit_per_minute=self.settings.rate_limit_per_minute,
            max_body_bytes=self.settings.max_body_bytes,
            body_read_timeout_seconds=self.settings.body_read_timeout_seconds,
            body_read_total_timeout_seconds=self.settings.body_read_total_timeout_seconds,
        )
        # Added last, so outermost: CORS answers preflights before the API-key
        # check and adds its headers to the hardening middleware's rejections.
        if self.settings.cors_origins:
            app.add_middleware(
                CORSMiddleware,
                allow_origins=list(self.settings.cors_origins),
                allow_credentials=False,
                allow_methods=list(self.CORS_METHODS),
                allow_headers=list(self.CORS_HEADERS),
            )
        graphs = TenantGraphs(self.repo, self.authenticator)
        HealthRoutes(
            self.repo,
            job_store=self.job_store,
            evolution_worker=self.evolution_worker,
        ).register(app)
        GraphRoutes(graphs, self.llm).register(app)
        EvolutionRoutes(graphs, self.evolution_runner).register(app)
        return app

    @asynccontextmanager
    async def lifespan(self, app: FastAPI) -> AsyncIterator[None]:
        """Open the repository for the lifetime of `app`, then close resources.

        Args:
            app: The application; `app.state.repo` and `app.state.llm` are set.

        Yields:
            Control while the application serves requests.
        """
        app.state.repo = self.repo
        app.state.llm = self.llm
        close_llm = getattr(self.llm, "close", None)
        await self.repo.initialize()
        logger.info(
            "service_started",
            backend=type(self.repo).__name__,
            environment=self.settings.environment,
            authenticated=self.settings.authenticated,
        )
        try:
            yield
        finally:
            if close_llm is not None:
                await close_llm()
            await self.repo.close()
            logger.info("service_stopped", backend=type(self.repo).__name__)

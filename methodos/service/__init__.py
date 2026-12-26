"""The `methodos` hosted service.

`ApiApplication` assembles the FastAPI app from a repository, an LLM client
and `ServiceSettings`. The module-level `app` is built from environment
variables at import time for `uvicorn methodos.service:app`; importing this
module therefore fails closed with `ValueError` when the environment is
unsafe, for example `METHODOS_ENV=production` without API keys.

Layout:
- `settings`: `ServiceSettings`, `TokenBudgetSettings`.
- `security`: `RequestValidator`, `ApiKeyRoles`, `ApiKeyAuthenticator`.
- `middleware`: `RequestHardeningMiddleware` and its `BufferedReceive`.
- `errors`: `ErrorResponder`, the stable error envelope.
- `budgets`: `ScopedBudgetFactory` for durable per-scope token budgets.
- `routes`: `HealthRoutes`, `GraphRoutes`, `EvolutionRoutes`.
- `models`: HTTP request and response DTOs.
- `runners`: evolution runner capabilities.
- `app`: `ApiApplication`.
"""

from __future__ import annotations

from methodos.service.app import ApiApplication
from methodos.service.budgets import ScopedBudgetFactory
from methodos.service.errors import ErrorResponder
from methodos.service.middleware import BufferedReceive, RequestHardeningMiddleware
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
from methodos.service.routes import EvolutionRoutes, GraphRoutes, HealthRoutes
from methodos.service.runners import (
    EvolutionRunner,
    IdempotentEvolutionRunner,
    TenantScopedEvolutionRunner,
)
from methodos.service.security import ApiKeyAuthenticator, ApiKeyRoles, RequestValidator
from methodos.service.settings import ServiceSettings, TokenBudgetSettings

app = ApiApplication.from_env().build()

__all__ = [
    "ApiApplication",
    "ApiKeyAuthenticator",
    "ApiKeyRoles",
    "BufferedReceive",
    "ErrorResponder",
    "ErrorResponse",
    "EvolutionJobStatus",
    "EvolutionRoutes",
    "EvolutionRunner",
    "EvolveRequest",
    "EvolveResponse",
    "GraphCreateRequest",
    "GraphRoutes",
    "GuidanceRequest",
    "GuidanceResponse",
    "HealthResponse",
    "HealthRoutes",
    "IdempotentEvolutionRunner",
    "ReadinessResponse",
    "RequestHardeningMiddleware",
    "RequestValidator",
    "ScopedBudgetFactory",
    "ServiceSettings",
    "SnapshotResponse",
    "TenantScopedEvolutionRunner",
    "TokenBudgetSettings",
    "app",
]

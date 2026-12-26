"""The `methodos` hosted service.

`ApiApplication` assembles the FastAPI app from a repository, an LLM client
and `ServiceSettings`. Importing this package or its modules has no side
effects; the ASGI server imports `methodos.service.asgi`, whose module-level
`app` is built from environment variables (`uvicorn methodos.service.asgi:app`).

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
- `asgi`: the `app` entry point for ASGI servers.
"""

from __future__ import annotations

from methodos.service.app import ApiApplication
from methodos.service.budgets import ScopedBudgetFactory
from methodos.service.errors import ErrorResponder
from methodos.service.middleware import BufferedReceive, RequestHardeningMiddleware
from methodos.service.models import (
    ErrorResponse,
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

__all__ = [
    "ApiApplication",
    "ApiKeyAuthenticator",
    "ApiKeyRoles",
    "BufferedReceive",
    "ErrorResponder",
    "ErrorResponse",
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
]

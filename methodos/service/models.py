"""HTTP request and response models of the service.

These Pydantic DTOs are the wire format; they stay separate from the domain
models in `methodos.domain.schema` so the API can evolve independently.
Their docstrings and fields are part of the published OpenAPI document.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from methodos.service.security import RequestValidator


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

"""Request validation, API-key roles and authentication for the service.

`RequestValidator` checks identifiers and deployment settings before they
reach a repository or runner. `ApiKeyRoles` holds the parsed
`METHODOS_API_KEY_ROLES` mapping and `ApiKeyAuthenticator` resolves the
tenant and roles of a request from its `x-api-key` header.
"""

from __future__ import annotations

import hashlib
import re
import secrets
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import ClassVar
from urllib.parse import urlsplit

from fastapi import HTTPException, Request

from methodos.storage import FilesystemRepository, Repository

__all__ = [
    "ApiKeyAuthenticator",
    "ApiKeyRoles",
    "RequestValidator",
]


class RequestValidator:
    """Validates identifiers, headers and deployment modes.

    Attributes:
        GRAPH_ID_PATTERN: Allowed graph and job identifiers.
        IDEMPOTENCY_KEY_PATTERN: Allowed `Idempotency-Key` header values.
        TENANT_ID_PATTERN: Allowed tenant identifiers.
        REQUEST_ID_PATTERN: Allowed caller-supplied `x-request-id` values.
        RUNTIME_MODES: Accepted `METHODOS_ENV` values.
        SHARED_MODES: Modes that require credentials and shared persistence.
    """

    GRAPH_ID_PATTERN: ClassVar[str] = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$"
    IDEMPOTENCY_KEY_PATTERN: ClassVar[str] = r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$"
    TENANT_ID_PATTERN: ClassVar[str] = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"
    REQUEST_ID_PATTERN: ClassVar[str] = r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$"
    RUNTIME_MODES: ClassVar[frozenset[str]] = frozenset(
        {"development", "test", "staging", "production"}
    )
    SHARED_MODES: ClassVar[frozenset[str]] = frozenset({"staging", "production"})

    @classmethod
    def graph_id(cls, graph_id: str) -> str:
        """Validate a graph identifier before it reaches a repository.

        Args:
            graph_id: Identifier taken from the request path.

        Returns:
            The unchanged identifier.

        Raises:
            HTTPException: 422 when the identifier is malformed.
        """
        if re.fullmatch(cls.GRAPH_ID_PATTERN, graph_id) is None:
            raise HTTPException(status_code=422, detail="invalid graph_id")
        return graph_id

    @classmethod
    def tenant_id(cls, tenant_id: str) -> str:
        """Validate a tenant identifier before it enters the request context.

        Args:
            tenant_id: Configured or authenticated tenant identifier.

        Returns:
            The unchanged identifier.

        Raises:
            ValueError: When the identifier is malformed.
        """
        if re.fullmatch(cls.TENANT_ID_PATTERN, tenant_id) is None:
            raise ValueError("tenant ids must match the tenant identifier pattern")
        return tenant_id

    @classmethod
    def idempotency_key(cls, key: str | None) -> str | None:
        """Validate an optional idempotency key before passing it to a runner.

        Args:
            key: The `Idempotency-Key` header, if supplied.

        Returns:
            The unchanged key, or `None` when absent.

        Raises:
            HTTPException: 422 when the key is malformed.
        """
        if key is None:
            return None
        if re.fullmatch(cls.IDEMPOTENCY_KEY_PATTERN, key) is None:
            raise HTTPException(status_code=422, detail="invalid Idempotency-Key")
        return key

    @classmethod
    def request_id(cls, supplied: str | None) -> str:
        """Return a safe correlation id for a request.

        Args:
            supplied: The caller's `x-request-id` header, if any.

        Returns:
            `supplied` when it is well formed, otherwise a fresh UUID4.
        """
        if supplied and re.fullmatch(cls.REQUEST_ID_PATTERN, supplied):
            return supplied
        return str(uuid.uuid4())

    @staticmethod
    def if_match_revision(if_match: str | None) -> int:
        """Parse the integer revision of an `If-Match` header.

        Args:
            if_match: The raw header value, optionally quoted.

        Returns:
            The non-negative expected revision.

        Raises:
            HTTPException: 428 when the header is missing, 400 when it is not
                a non-negative integer.
        """
        if if_match is None:
            raise HTTPException(status_code=428, detail="If-Match revision is required")
        try:
            expected_revision = int(if_match.strip('"'))
        except ValueError:
            raise HTTPException(
                status_code=400, detail="If-Match must be an integer revision"
            ) from None
        if expected_revision < 0:
            raise HTTPException(status_code=400, detail="If-Match must be non-negative")
        return expected_revision

    @staticmethod
    def cors_origins(origins: Sequence[str], *, authenticated: bool) -> tuple[str, ...]:
        """Validate explicit browser origins before enabling CORS.

        Wildcard origins are rejected for authenticated services because they
        make browser-origin policy indistinguishable from public access.

        Args:
            origins: Configured origins.
            authenticated: Whether API keys or tenant keys are configured.

        Returns:
            The validated origins.

        Raises:
            ValueError: When an origin is a wildcard or not a bare origin.
        """
        for origin in origins:
            parsed = urlsplit(origin)
            if origin == "*":
                if authenticated:
                    raise ValueError("wildcard CORS origins are not allowed with authentication")
                raise ValueError("invalid CORS origin: '*' requires an explicit origin")
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.path
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError(f"invalid CORS origin: {origin!r}")
        return tuple(origins)

    @classmethod
    def runtime_mode(
        cls,
        mode: str,
        *,
        authenticated: bool,
        credentials: Sequence[str] = (),
        role_keys: frozenset[str] = frozenset(),
    ) -> str:
        """Fail closed for credential settings unsafe on shared hosts.

        API authentication is disabled by default for developer ergonomics,
        which is not safe for a shared staging or production service.

        Args:
            mode: Raw `METHODOS_ENV` value.
            authenticated: Whether any API or tenant key is configured.
            credentials: Every configured API or tenant key.
            role_keys: Keys with an explicit role assignment.

        Returns:
            The normalized mode.

        Raises:
            ValueError: When the mode is unknown or a shared mode lacks
                strong credentials with explicit roles.
        """
        normalized = mode.strip().lower() or "development"
        if normalized not in cls.RUNTIME_MODES:
            raise ValueError(
                "METHODOS_ENV must be one of development, test, staging, or production"
            )
        if normalized in cls.SHARED_MODES:
            if not authenticated:
                raise ValueError(
                    f"METHODOS_ENV={normalized} requires METHODOS_API_KEYS or METHODOS_TENANT_KEYS"
                )
            if any(len(credential) < 16 for credential in credentials):
                raise ValueError(
                    f"METHODOS_ENV={normalized} requires API and tenant keys of at least "
                    "16 characters"
                )
            if set(role_keys) != set(credentials):
                raise ValueError(
                    f"METHODOS_ENV={normalized} requires explicit roles for every configured "
                    "API key"
                )
        return normalized

    @classmethod
    def shared_persistence(cls, mode: str, repo: Repository) -> None:
        """Reject process-local persistence for shared deployment modes.

        Args:
            mode: Normalized runtime mode.
            repo: The configured repository.

        Raises:
            ValueError: When a shared mode uses the filesystem backend.
        """
        if mode in cls.SHARED_MODES and isinstance(repo, FilesystemRepository):
            raise ValueError(
                f"METHODOS_ENV={mode} requires SQLite or Postgres persistence; "
                "filesystem is process-local"
            )


@dataclass(frozen=True, slots=True)
class ApiKeyRoles:
    """Roles granted to each configured API key.

    Attributes:
        roles_by_key: Explicit roles per key.
        VALID_ROLES: Every known role.
        DEFAULT_ROLES: Roles of an authenticated key without an assignment.
        GRANTS: Roles that satisfy each required role.
    """

    roles_by_key: Mapping[str, frozenset[str]] = field(default_factory=dict)

    VALID_ROLES: ClassVar[frozenset[str]] = frozenset({"reader", "writer", "operator"})
    DEFAULT_ROLES: ClassVar[frozenset[str]] = frozenset({"writer"})
    GRANTS: ClassVar[Mapping[str, frozenset[str]]] = {
        "reader": frozenset({"reader", "writer", "operator"}),
        "writer": frozenset({"writer", "operator"}),
        "operator": frozenset({"operator"}),
    }

    @classmethod
    def parse(cls, raw: str) -> ApiKeyRoles:
        """Parse `key=role|role` entries without exposing key material.

        Args:
            raw: Comma-separated entries from `METHODOS_API_KEY_ROLES`.

        Returns:
            The parsed role mapping.

        Raises:
            ValueError: When an entry is malformed, names an unknown role or
                repeats a key.
        """
        roles_by_key: dict[str, frozenset[str]] = {}
        for entry in raw.split(","):
            item = entry.strip()
            if not item:
                continue
            try:
                raw_key, raw_roles = item.split("=", maxsplit=1)
            except ValueError as exc:
                raise ValueError(
                    "METHODOS_API_KEY_ROLES must be comma-separated key=role|role entries"
                ) from exc
            key = raw_key.strip()
            roles = frozenset(role.strip().lower() for role in raw_roles.split("|") if role.strip())
            if not key or not roles or not roles <= cls.VALID_ROLES:
                raise ValueError("METHODOS_API_KEY_ROLES contains an invalid key or role")
            if key in roles_by_key:
                raise ValueError("duplicate API key in METHODOS_API_KEY_ROLES")
            roles_by_key[key] = roles
        return cls(roles_by_key)

    def keys(self) -> frozenset[str]:
        """Return the keys with an explicit role assignment.

        Returns:
            The assigned keys.
        """
        return frozenset(self.roles_by_key)

    def validate_keys(self, configured_keys: Sequence[str]) -> None:
        """Reject role assignments that cannot affect an authenticated key.

        A typo in a production role mapping must fail startup instead of
        creating a false impression that a key has been restricted.

        Args:
            configured_keys: Every configured API or tenant key.

        Raises:
            ValueError: When a role is assigned to an unknown key.
        """
        unknown_keys = sorted(set(self.roles_by_key) - set(configured_keys))
        if unknown_keys:
            raise ValueError(
                "METHODOS_API_KEY_ROLES contains keys that are not configured: "
                + ", ".join(repr(key) for key in unknown_keys)
            )

    def for_key(self, key: str) -> frozenset[str]:
        """Return the roles of an authenticated key.

        Args:
            key: The matched API or tenant key.

        Returns:
            The explicit roles, or `DEFAULT_ROLES`.
        """
        return self.roles_by_key.get(key, self.DEFAULT_ROLES)

    @classmethod
    def require(cls, granted: frozenset[str], role: str) -> None:
        """Require that `granted` satisfies `role`.

        Args:
            granted: Roles of the current request.
            role: The role the operation needs.

        Raises:
            HTTPException: 403 when no granted role satisfies `role`.
        """
        if not granted.intersection(cls.GRANTS[role]):
            raise HTTPException(status_code=403, detail=f"{role} role is required")


class ApiKeyAuthenticator:
    """Authenticates requests with API keys or per-tenant keys.

    Attributes:
        api_keys: Accepted keys for the single configured tenant.
        tenant_keys: Key of each tenant; when set, it replaces `api_keys`.
        tenant_id: Tenant of requests in single-tenant mode.
        roles: Roles granted to each key.
    """

    def __init__(
        self,
        *,
        api_keys: Sequence[str] = (),
        tenant_keys: Mapping[str, str] | None = None,
        tenant_id: str = "default",
        roles: ApiKeyRoles | None = None,
    ) -> None:
        """Initialize the authenticator.

        Args:
            api_keys: Accepted keys for the single configured tenant.
            tenant_keys: Key of each tenant.
            tenant_id: Tenant of requests in single-tenant mode.
            roles: Roles granted to each key.
        """
        self.api_keys = tuple(api_keys)
        self.tenant_keys: Mapping[str, str] = dict(tenant_keys or {})
        self.tenant_id = tenant_id
        self.roles = roles or ApiKeyRoles()

    @property
    def enabled(self) -> bool:
        """Whether requests must present a key."""
        return bool(self.api_keys or self.tenant_keys)

    @property
    def tenant_scoped(self) -> bool:
        """Whether graphs and jobs are isolated per tenant."""
        return bool(self.tenant_keys)

    def authenticate(self, request: Request) -> str:
        """Authenticate a request, record its roles and return its tenant.

        Args:
            request: The incoming request; `request.state.roles` is set when
                a key matches.

        Returns:
            The authenticated tenant id.

        Raises:
            HTTPException: 401 for a missing or invalid key, 403 when the
                `x-tenant-id` header names another tenant.
        """
        supplied_key = request.headers.get("x-api-key", "")
        requested_tenant = request.headers.get("x-tenant-id")
        if self.tenant_keys:
            for tenant_id, tenant_key in self.tenant_keys.items():
                if secrets.compare_digest(supplied_key, tenant_key):
                    if requested_tenant and requested_tenant != tenant_id:
                        raise HTTPException(status_code=403, detail="tenant mismatch")
                    request.state.roles = self.roles.for_key(supplied_key)
                    return tenant_id
            raise HTTPException(status_code=401, detail="missing or invalid API key")
        if self.api_keys:
            matched_key = next(
                (
                    configured_key
                    for configured_key in self.api_keys
                    if secrets.compare_digest(supplied_key, configured_key)
                ),
                None,
            )
            if matched_key is None:
                raise HTTPException(status_code=401, detail="missing or invalid API key")
            request.state.roles = self.roles.for_key(matched_key)
        if requested_tenant and requested_tenant != self.tenant_id:
            raise HTTPException(status_code=403, detail="tenant mismatch")
        return self.tenant_id

    def request_tenant(self, request: Request) -> str:
        """Return the tenant assigned to `request` by the middleware.

        Args:
            request: The current request.

        Returns:
            The authenticated tenant, or the configured tenant when
            authentication is disabled.
        """
        tenant_id: str = getattr(request.state, "tenant_id", self.tenant_id)
        return RequestValidator.tenant_id(tenant_id)

    def require_role(self, request: Request, role: str) -> None:
        """Require a role assigned by the authentication middleware.

        Args:
            request: The current request.
            role: The role the operation needs.

        Raises:
            HTTPException: 403 when the request lacks the role.
        """
        granted: frozenset[str] = getattr(request.state, "roles", ApiKeyRoles.VALID_ROLES)
        ApiKeyRoles.require(granted, role)

    def storage_graph_id(self, tenant_id: str, graph_id: str) -> str:
        """Map a public graph id into an isolated tenant namespace.

        Args:
            tenant_id: The request tenant.
            graph_id: The public graph id.

        Returns:
            `graph_id` in single-tenant mode, else a tenant-scoped digest.
        """
        if not self.tenant_keys:
            return graph_id
        return hashlib.sha256(f"{tenant_id}:{graph_id}".encode()).hexdigest()

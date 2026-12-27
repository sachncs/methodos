"""Environment-driven configuration of the hosted service.

`ServiceSettings.from_env()` reads authentication, request-limit, CORS and
runtime-mode variables; `TokenBudgetSettings.from_env()` reads the optional
durable token-budget variables. Both validate eagerly and raise `ValueError`
with the variable name, so a misconfigured deployment fails at startup.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field

from methodos.llm import TokenPricing
from methodos.service.security import ApiKeyRoles, RequestValidator

__all__ = [
    "EnvironmentReader",
    "ServiceSettings",
    "TokenBudgetSettings",
]


@dataclass(frozen=True, slots=True)
class EnvironmentReader:
    """Typed accessors over a mapping of environment variables.

    Attributes:
        environ: Variables to read.
    """

    environ: Mapping[str, str]

    @classmethod
    def of(cls, environ: Mapping[str, str] | None) -> EnvironmentReader:
        """Return a reader over `environ`, defaulting to `os.environ`.

        Args:
            environ: Variables to read, or `None` for the process environment.

        Returns:
            The reader.
        """
        return cls(os.environ if environ is None else environ)

    def raw(self, name: str, default: str = "") -> str:
        """Return the unmodified value of a variable.

        Args:
            name: Variable name.
            default: Value used when the variable is unset.

        Returns:
            The value as set, or `default`.
        """
        return self.environ.get(name, default)

    def text(self, name: str, default: str = "") -> str:
        """Return the value of a variable without surrounding whitespace.

        Args:
            name: Variable name.
            default: Value used when the variable is unset.

        Returns:
            The stripped value, or `default` stripped.
        """
        return self.environ.get(name, default).strip()

    def items(self, name: str) -> tuple[str, ...]:
        """Split a comma-separated variable.

        Args:
            name: Variable name.

        Returns:
            The non-empty stripped entries, in order; empty when unset.
        """
        return tuple(item.strip() for item in self.raw(name).split(",") if item.strip())

    def integer(self, name: str, default: int, requirement: str) -> int:
        """Parse an integer, naming the variable when it is malformed.

        Args:
            name: Variable name.
            default: Value used when the variable is unset or blank.
            requirement: What the value must be, for the error message.

        Returns:
            The value.

        Raises:
            ValueError: `"<name> must be <requirement>"` when the value is not
                an integer.
        """
        raw = self.text(name)
        if not raw:
            return default
        try:
            return int(raw)
        except ValueError as exc:
            raise ValueError(f"{name} must be {requirement}") from exc

    def nonnegative_int(self, name: str, default: int) -> int:
        """Parse an integer that is zero or more.

        Args:
            name: Variable name.
            default: Value used when the variable is unset or blank.

        Returns:
            The value.

        Raises:
            ValueError: When the value is not a non-negative integer.
        """
        requirement = "a non-negative integer"
        value = self.integer(name, default, requirement)
        if value < 0:
            raise ValueError(f"{name} must be {requirement}")
        return value

    def positive_int(self, name: str, default: int) -> int:
        """Parse an integer that is one or more.

        Args:
            name: Variable name.
            default: Value used when the variable is unset or blank.

        Returns:
            The value.

        Raises:
            ValueError: When the value is not a positive integer.
        """
        requirement = "a positive integer"
        value = self.integer(name, default, requirement)
        if value <= 0:
            raise ValueError(f"{name} must be {requirement}")
        return value

    def optional_positive_int(self, name: str) -> int | None:
        """Parse an optional positive integer.

        Args:
            name: Variable name.

        Returns:
            The value, or `None` when unset or blank.

        Raises:
            ValueError: When the value is not a positive integer.
        """
        raw = self.text(name)
        if not raw:
            return None
        try:
            value = int(raw)
        except ValueError as exc:
            raise ValueError(f"{name} must be a positive integer") from exc
        if value <= 0:
            raise ValueError(f"{name} must be a positive integer")
        return value

    def optional_nonnegative_float(self, name: str) -> float | None:
        """Parse an optional finite non-negative decimal.

        Args:
            name: Variable name.

        Returns:
            The value, or `None` when unset or blank.

        Raises:
            ValueError: When the value is not a finite non-negative number.
        """
        raw = self.text(name)
        if not raw:
            return None
        try:
            value = float(raw)
        except ValueError as exc:
            raise ValueError(f"{name} must be a non-negative number") from exc
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a non-negative number")
        return value

    def positive_float(self, name: str, default: float) -> float:
        """Parse a finite positive decimal.

        Args:
            name: Variable name.
            default: Value used when the variable is unset or blank.

        Returns:
            The value.

        Raises:
            ValueError: When the value is not a finite positive number.
        """
        raw = self.text(name)
        if not raw:
            return default
        try:
            value = float(raw)
        except ValueError as exc:
            raise ValueError(f"{name} must be a positive number") from exc
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a positive number")
        return value


@dataclass(frozen=True, slots=True, kw_only=True)
class TokenBudgetSettings:
    """Optional durable per-scope LLM token budget.

    Attributes:
        max_total_tokens: Cumulative token ceiling per scope.
        max_input_tokens: Per-request input-token ceiling.
        max_total_cost_usd: Cumulative cost ceiling per scope.
        input_cost_per_1k_usd: Price of 1000 input tokens.
        output_cost_per_1k_usd: Price of 1000 output tokens.
    """

    max_total_tokens: int | None = None
    max_input_tokens: int | None = None
    max_total_cost_usd: float | None = None
    input_cost_per_1k_usd: float | None = None
    output_cost_per_1k_usd: float | None = None

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> TokenBudgetSettings:
        """Read `METHODOS_TOKEN_BUDGET_*` and `METHODOS_TOKEN_PRICE_*`.

        Args:
            environ: Variables to read; defaults to `os.environ`.

        Returns:
            The parsed settings.

        Raises:
            ValueError: When a value is malformed.
        """
        reader = EnvironmentReader.of(environ)
        return cls(
            max_total_tokens=reader.optional_positive_int("METHODOS_TOKEN_BUDGET_TOTAL"),
            max_input_tokens=reader.optional_positive_int("METHODOS_TOKEN_BUDGET_INPUT"),
            max_total_cost_usd=reader.optional_nonnegative_float("METHODOS_TOKEN_BUDGET_COST_USD"),
            input_cost_per_1k_usd=reader.optional_nonnegative_float(
                "METHODOS_TOKEN_PRICE_INPUT_PER_1K_USD"
            ),
            output_cost_per_1k_usd=reader.optional_nonnegative_float(
                "METHODOS_TOKEN_PRICE_OUTPUT_PER_1K_USD"
            ),
        )

    @property
    def pricing_configured(self) -> bool:
        """Whether any pricing variable is set."""
        return any(
            value is not None
            for value in (
                self.max_total_cost_usd,
                self.input_cost_per_1k_usd,
                self.output_cost_per_1k_usd,
            )
        )

    def limits(self) -> tuple[int, int] | None:
        """Return `(max_total_tokens, max_input_tokens)` when budgets are on.

        Returns:
            The token limits, or `None` when durable budgets are disabled.

        Raises:
            ValueError: When only one token limit is set, or pricing is set
                without token limits.
        """
        total = self.max_total_tokens
        maximum_input = self.max_input_tokens
        if total is None and maximum_input is None:
            if self.pricing_configured:
                raise ValueError(
                    "METHODOS_TOKEN_BUDGET_TOTAL and METHODOS_TOKEN_BUDGET_INPUT must be set "
                    "when pricing is configured"
                )
            return None
        if total is None or maximum_input is None:
            raise ValueError(
                "METHODOS_TOKEN_BUDGET_TOTAL and METHODOS_TOKEN_BUDGET_INPUT must be set together"
            )
        return total, maximum_input

    def pricing(self) -> TokenPricing | None:
        """Return the configured pricing, if any.

        Returns:
            The pricing, or `None` when no pricing variable is set.

        Raises:
            ValueError: When only some pricing variables are set.
        """
        if not self.pricing_configured:
            return None
        if (
            self.max_total_cost_usd is None
            or self.input_cost_per_1k_usd is None
            or self.output_cost_per_1k_usd is None
        ):
            raise ValueError(
                "METHODOS_TOKEN_BUDGET_COST_USD, METHODOS_TOKEN_PRICE_INPUT_PER_1K_USD, "
                "and METHODOS_TOKEN_PRICE_OUTPUT_PER_1K_USD must be set together"
            )
        return TokenPricing(
            max_total_cost_usd=self.max_total_cost_usd,
            input_cost_per_1k_usd=self.input_cost_per_1k_usd,
            output_cost_per_1k_usd=self.output_cost_per_1k_usd,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ServiceSettings:
    """Validated service configuration.

    Attributes:
        api_keys: Accepted keys for the single configured tenant.
        tenant_keys: Key of each tenant; when set, it replaces `api_keys`.
        tenant_id: Tenant of requests in single-tenant mode.
        api_key_roles: Roles granted to each key.
        environment: Normalized runtime mode.
        rate_limit_per_minute: Requests per minute per client; 0 disables.
        max_body_bytes: Largest accepted request body.
        body_read_timeout_seconds: Deadline for each request-body chunk.
        body_read_total_timeout_seconds: Deadline for the whole request body.
        cors_origins: Browser origins allowed by CORS.
    """

    api_keys: tuple[str, ...] = ()
    tenant_keys: Mapping[str, str] = field(default_factory=dict)
    tenant_id: str = "default"
    api_key_roles: ApiKeyRoles = field(default_factory=ApiKeyRoles)
    environment: str = "development"
    rate_limit_per_minute: int = 0
    max_body_bytes: int = 1024 * 1024
    body_read_timeout_seconds: float = 10.0
    body_read_total_timeout_seconds: float = 30.0
    cors_origins: tuple[str, ...] = ()

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> ServiceSettings:
        """Read and validate the `METHODOS_*` service variables.

        Args:
            environ: Variables to read; defaults to `os.environ`.

        Returns:
            The validated settings.

        Raises:
            ValueError: When a variable is malformed, the combination is
                unsafe for the runtime mode, or the removed single-key
                `METHODOS_API_KEY` is set (rejected so that an old
                configuration fails instead of silently disabling auth).
        """
        reader = EnvironmentReader.of(environ)
        if reader.text("METHODOS_API_KEY"):
            raise ValueError(
                "METHODOS_API_KEY is not read; set METHODOS_API_KEYS (comma-separated) instead"
            )
        api_keys = reader.items("METHODOS_API_KEYS")
        tenant_keys = cls.parse_tenant_keys(reader.text("METHODOS_TENANT_KEYS"))
        tenant_id = RequestValidator.tenant_id(
            reader.text("METHODOS_TENANT_ID", "default") or "default"
        )
        roles = ApiKeyRoles.parse(reader.raw("METHODOS_API_KEY_ROLES"))
        credentials = tuple(tenant_keys.values()) if tenant_keys else api_keys
        roles.validate_keys(credentials)
        environment = RequestValidator.runtime_mode(
            reader.raw("METHODOS_ENV", "development"),
            authenticated=bool(api_keys or tenant_keys),
            credentials=credentials,
            role_keys=roles.keys(),
        )
        rate_limit = reader.nonnegative_int("METHODOS_RATE_LIMIT_PER_MINUTE", 0)
        max_body_bytes = reader.positive_int("METHODOS_MAX_BODY_BYTES", 1024 * 1024)
        body_read_timeout = reader.positive_float("METHODOS_BODY_READ_TIMEOUT_SECONDS", 10.0)
        body_read_total_timeout = reader.positive_float(
            "METHODOS_BODY_READ_TOTAL_TIMEOUT_SECONDS", 30.0
        )
        cors_origins = RequestValidator.cors_origins(
            reader.items("METHODOS_CORS_ORIGINS"),
            authenticated=bool(api_keys or tenant_keys),
        )
        return cls(
            api_keys=api_keys,
            tenant_keys=tenant_keys,
            tenant_id=tenant_id,
            api_key_roles=roles,
            environment=environment,
            rate_limit_per_minute=rate_limit,
            max_body_bytes=max_body_bytes,
            body_read_timeout_seconds=body_read_timeout,
            body_read_total_timeout_seconds=body_read_total_timeout,
            cors_origins=cors_origins,
        )

    @staticmethod
    def parse_tenant_keys(raw: str) -> dict[str, str]:
        """Parse `tenant:key` pairs from `METHODOS_TENANT_KEYS`.

        Args:
            raw: The stripped variable value.

        Returns:
            Key of each tenant; empty when `raw` is empty.

        Raises:
            ValueError: When a pair is malformed, a key is empty, a tenant id
                is invalid or repeated, or two tenants share a key (requests
                would silently resolve to the first tenant).
        """
        tenant_keys: dict[str, str] = {}
        if not raw:
            return tenant_keys
        for item in raw.split(","):
            try:
                raw_tenant_id, raw_tenant_key = item.split(":", maxsplit=1)
            except ValueError as exc:
                raise ValueError(
                    "METHODOS_TENANT_KEYS must be comma-separated tenant:key pairs"
                ) from exc
            tenant_id = RequestValidator.tenant_id(raw_tenant_id.strip())
            tenant_key = raw_tenant_key.strip()
            if not tenant_key:
                raise ValueError("METHODOS_TENANT_KEYS cannot contain empty keys")
            if tenant_id in tenant_keys:
                raise ValueError(f"duplicate tenant id: {tenant_id}")
            owner = next((other for other, key in tenant_keys.items() if key == tenant_key), None)
            if owner is not None:
                raise ValueError(
                    f"METHODOS_TENANT_KEYS: key of tenant {tenant_id} is already assigned "
                    f"to tenant {owner}"
                )
            tenant_keys[tenant_id] = tenant_key
        return tenant_keys

    @property
    def authenticated(self) -> bool:
        """Whether requests must present an API or tenant key."""
        return bool(self.api_keys or self.tenant_keys)

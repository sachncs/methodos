"""Token budgets that cap LLM spend per tenant, graph or deployment.

Every budget implements the single :class:`TokenBudget` protocol:
``reserve_async`` charges one request, ``budget_for`` selects the budget that
applies to a request scope, and ``close`` releases owned resources.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Protocol

import structlog

from methodos.llm.errors import BudgetExceededError
from methodos.storage.backends import PostgresPool, SqliteDatabase

__all__ = [
    "BudgetFactory",
    "InMemoryTokenBudget",
    "PostgresTokenBudget",
    "SQLiteTokenBudget",
    "ScopedTokenBudget",
    "TokenBudget",
    "TokenLimits",
    "TokenPricing",
]

logger = structlog.get_logger(__name__)


class TokenBudget(Protocol):
    """Contract every token budget satisfies."""

    async def reserve_async(self, *, system: str, user: str, output_tokens: int) -> int:
        """Atomically reserve one request and return its estimated input tokens.

        Args:
            system: System prompt text.
            user: User prompt text.
            output_tokens: Maximum tokens the provider may generate.

        Returns:
            The estimated number of input tokens.

        Raises:
            BudgetExceededError: If the request would exceed a limit.
            ValueError: If `output_tokens` is not positive.
        """
        ...

    def budget_for(self, scope: str | None) -> TokenBudget:
        """Return the budget that accounts for requests in `scope`.

        Args:
            scope: The caller's request scope, or None when it has none.

        Returns:
            The budget to reserve from.
        """
        ...

    async def close(self) -> None:
        """Release any resources the budget owns."""
        ...


class BudgetFactory(Protocol):
    """Builds the budget of one scope and owns resources those budgets share."""

    def __call__(self, scope: str) -> TokenBudget:
        """Build the budget of `scope`.

        Args:
            scope: A non-empty request scope.

        Returns:
            The budget dedicated to `scope`.
        """
        ...

    async def close(self) -> None:
        """Release resources shared by the budgets this factory built."""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class TokenPricing:
    """Provider pricing and a cumulative estimated-cost ceiling in USD.

    Attributes:
        max_total_cost_usd: Cumulative cost ceiling.
        input_cost_per_1k_usd: Price of 1000 input tokens.
        output_cost_per_1k_usd: Price of 1000 output tokens.
    """

    max_total_cost_usd: float
    input_cost_per_1k_usd: float
    output_cost_per_1k_usd: float

    def __post_init__(self) -> None:
        """Validate non-negative prices and a positive cumulative ceiling.

        Raises:
            ValueError: If the ceiling is not positive or a price is negative.
        """
        if self.max_total_cost_usd <= 0:
            raise ValueError("max_total_cost_usd must be positive")
        if self.input_cost_per_1k_usd < 0 or self.output_cost_per_1k_usd < 0:
            raise ValueError("token prices must be non-negative")

    def estimate(self, *, input_tokens: int, output_tokens: int) -> float:
        """Estimate one request's cost from its token counts.

        Args:
            input_tokens: Estimated input tokens.
            output_tokens: Maximum output tokens.

        Returns:
            The estimated cost in USD.
        """
        return (input_tokens * self.input_cost_per_1k_usd / 1000) + (
            output_tokens * self.output_cost_per_1k_usd / 1000
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class TokenLimits:
    """Per-request and cumulative limits shared by every budget store.

    Attributes:
        max_total_tokens: Cumulative token ceiling.
        max_input_tokens: Per-request input-token ceiling.
        pricing: Optional pricing with a cumulative cost ceiling.
    """

    max_total_tokens: int
    max_input_tokens: int
    pricing: TokenPricing | None = None

    def __post_init__(self) -> None:
        """Validate positive token limits.

        Raises:
            ValueError: If a limit is not positive.
        """
        if self.max_total_tokens <= 0:
            raise ValueError("max_total_tokens must be positive")
        if self.max_input_tokens <= 0:
            raise ValueError("max_input_tokens must be positive")

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Estimate tokens conservatively at four characters per token.

        Args:
            text: Prompt text.

        Returns:
            At least one token.
        """
        return max(1, math.ceil(len(text) / 4))

    @property
    def max_cost_usd(self) -> float:
        """Return the cumulative cost ceiling, or infinity without pricing."""
        return self.pricing.max_total_cost_usd if self.pricing is not None else float("inf")

    def input_tokens(self, *, system: str, user: str, output_tokens: int) -> int:
        """Estimate and validate one request's input tokens.

        Args:
            system: System prompt text.
            user: User prompt text.
            output_tokens: Maximum output tokens for the request.

        Returns:
            The estimated input tokens.

        Raises:
            BudgetExceededError: If the input exceeds the per-request limit.
            ValueError: If `output_tokens` is not positive.
        """
        input_tokens = self.estimate_tokens(system) + self.estimate_tokens(user)
        if input_tokens > self.max_input_tokens:
            raise BudgetExceededError.detected(
                f"LLM input budget exceeded: {input_tokens} > {self.max_input_tokens}",
                limit="input_tokens",
                requested_tokens=input_tokens,
                max_input_tokens=self.max_input_tokens,
            )
        if output_tokens <= 0:
            raise ValueError("output_tokens must be positive")
        return input_tokens

    def cost(self, *, input_tokens: int, output_tokens: int) -> float:
        """Return one request's estimated cost, zero without pricing.

        Args:
            input_tokens: Estimated input tokens.
            output_tokens: Maximum output tokens.

        Returns:
            The estimated cost in USD.
        """
        if self.pricing is None:
            return 0.0
        return self.pricing.estimate(input_tokens=input_tokens, output_tokens=output_tokens)


class InMemoryTokenBudget:
    """Shared, in-process token budget that can be injected per tenant.

    The budget uses a conservative four-characters-per-token estimate before
    dispatch. A caller can share one instance across clients and requests;
    successful or failed reservations both count because the provider may
    charge for failed attempts.
    """

    def __init__(
        self,
        *,
        max_total_tokens: int,
        max_input_tokens: int,
        pricing: TokenPricing | None = None,
    ) -> None:
        """Initialize positive cumulative and per-request input limits.

        Args:
            max_total_tokens: Cumulative token ceiling.
            max_input_tokens: Per-request input-token ceiling.
            pricing: Optional pricing with a cumulative cost ceiling.
        """
        self.limits = TokenLimits(
            max_total_tokens=max_total_tokens,
            max_input_tokens=max_input_tokens,
            pricing=pricing,
        )
        self.consumed_tokens = 0
        self.consumed_cost_usd = 0.0

    def reserve(self, *, system: str, user: str, output_tokens: int) -> int:
        """Reserve one request and return its estimated input-token count.

        Args:
            system: System prompt text.
            user: User prompt text.
            output_tokens: Maximum output tokens for the request.

        Returns:
            The estimated input tokens.

        Raises:
            BudgetExceededError: If the request would exceed a limit.
            ValueError: If `output_tokens` is not positive.
        """
        input_tokens = self.limits.input_tokens(
            system=system, user=user, output_tokens=output_tokens
        )
        requested = input_tokens + output_tokens
        if self.consumed_tokens + requested > self.limits.max_total_tokens:
            raise BudgetExceededError.detected(
                "LLM cumulative token budget exceeded: "
                f"{self.consumed_tokens + requested} > {self.limits.max_total_tokens}",
                limit="total_tokens",
                backend="memory",
                requested_tokens=requested,
                consumed_tokens=self.consumed_tokens,
            )
        request_cost = self.limits.cost(input_tokens=input_tokens, output_tokens=output_tokens)
        if self.consumed_cost_usd + request_cost > self.limits.max_cost_usd:
            raise BudgetExceededError.detected(
                "LLM cumulative cost budget exceeded: "
                f"{self.consumed_cost_usd + request_cost:.8f} > "
                f"{self.limits.max_cost_usd:.8f} USD",
                limit="cost_usd",
                backend="memory",
                request_cost_usd=request_cost,
                consumed_cost_usd=self.consumed_cost_usd,
            )
        self.consumed_tokens += requested
        self.consumed_cost_usd += request_cost
        logger.debug(
            "token_budget_reserved",
            backend="memory",
            requested_tokens=requested,
            consumed_tokens=self.consumed_tokens,
        )
        return input_tokens

    async def reserve_async(self, *, system: str, user: str, output_tokens: int) -> int:
        """Reserve one request; in-process accounting never blocks.

        Args:
            system: System prompt text.
            user: User prompt text.
            output_tokens: Maximum output tokens for the request.

        Returns:
            The estimated input tokens.

        Raises:
            BudgetExceededError: If the request would exceed a limit.
            ValueError: If `output_tokens` is not positive.
        """
        return self.reserve(system=system, user=user, output_tokens=output_tokens)

    def budget_for(self, scope: str | None) -> TokenBudget:
        """Return this budget; an unscoped budget covers every scope.

        Args:
            scope: Ignored request scope.

        Returns:
            This budget.
        """
        del scope
        return self

    async def close(self) -> None:
        """Release nothing; the budget owns no resources."""


class SQLiteTokenBudget(InMemoryTokenBudget):
    """SQLite-backed cumulative token budget shared across local workers.

    The reservation is committed in an ``IMMEDIATE`` SQLite transaction, so
    separate processes cannot reserve the same remaining budget concurrently.
    """

    def __init__(
        self,
        *,
        database_path: Path,
        key: str,
        max_total_tokens: int,
        max_input_tokens: int,
        pricing: TokenPricing | None = None,
    ) -> None:
        """Initialize a durable budget identified by `key`.

        Args:
            database_path: SQLite database file.
            key: Budget identity, shared by every worker using it.
            max_total_tokens: Cumulative token ceiling.
            max_input_tokens: Per-request input-token ceiling.
            pricing: Optional pricing with a cumulative cost ceiling.

        Raises:
            ValueError: If a limit is not positive or `key` is empty.
        """
        super().__init__(
            max_total_tokens=max_total_tokens,
            max_input_tokens=max_input_tokens,
            pricing=pricing,
        )
        if not key:
            raise ValueError("key must not be empty")
        self.database_path = Path(database_path)
        self.database = SqliteDatabase(self.database_path)
        self.key = key
        self.ensure_schema()

    def ensure_schema(self) -> None:
        """Create the durable budget table if needed."""
        self.database.apply_schema(
            (
                "CREATE TABLE IF NOT EXISTS token_budgets ("
                "key TEXT PRIMARY KEY, consumed_tokens INTEGER NOT NULL, "
                "consumed_cost_usd REAL NOT NULL DEFAULT 0)",
            ),
            added_columns={"token_budgets": {"consumed_cost_usd": "REAL NOT NULL DEFAULT 0"}},
        )

    def reserve(self, *, system: str, user: str, output_tokens: int) -> int:
        """Atomically reserve tokens in SQLite.

        Args:
            system: System prompt text.
            user: User prompt text.
            output_tokens: Maximum output tokens for the request.

        Returns:
            The estimated input tokens.

        Raises:
            BudgetExceededError: If the request would exceed a limit.
            ValueError: If `output_tokens` is not positive.
        """
        input_tokens = self.limits.input_tokens(
            system=system, user=user, output_tokens=output_tokens
        )
        requested = input_tokens + output_tokens
        with self.database.transaction() as connection:
            row = connection.execute(
                "SELECT consumed_tokens, consumed_cost_usd FROM token_budgets WHERE key = ?",
                (self.key,),
            ).fetchone()
            consumed = 0 if row is None else int(row[0])
            consumed_cost = 0.0 if row is None else float(row[1])
            total = consumed + requested
            if total > self.limits.max_total_tokens:
                raise BudgetExceededError.detected(
                    f"LLM cumulative token budget exceeded: {total} > {self.limits.max_total_tokens}",
                    limit="total_tokens",
                    backend="sqlite",
                    key=self.key,
                    requested_tokens=requested,
                    consumed_tokens=consumed,
                )
            total_cost = consumed_cost + self.limits.cost(
                input_tokens=input_tokens, output_tokens=output_tokens
            )
            if total_cost > self.limits.max_cost_usd:
                raise BudgetExceededError.detected(
                    f"LLM cumulative cost budget exceeded: {total_cost:.8f} > "
                    f"{self.limits.max_cost_usd:.8f} USD",
                    limit="cost_usd",
                    backend="sqlite",
                    key=self.key,
                    consumed_cost_usd=consumed_cost,
                )
            connection.execute(
                "INSERT INTO token_budgets (key, consumed_tokens, consumed_cost_usd) "
                "VALUES (?, ?, ?) ON CONFLICT(key) DO UPDATE SET "
                "consumed_tokens = excluded.consumed_tokens, "
                "consumed_cost_usd = excluded.consumed_cost_usd",
                (self.key, total, total_cost),
            )
        self.consumed_tokens = total
        self.consumed_cost_usd = total_cost
        logger.debug(
            "token_budget_reserved",
            backend="sqlite",
            key=self.key,
            requested_tokens=requested,
            consumed_tokens=total,
        )
        return input_tokens

    async def reserve_async(self, *, system: str, user: str, output_tokens: int) -> int:
        """Reserve without blocking the event loop on SQLite I/O.

        Args:
            system: System prompt text.
            user: User prompt text.
            output_tokens: Maximum output tokens for the request.

        Returns:
            The estimated input tokens.

        Raises:
            BudgetExceededError: If the request would exceed a limit.
            ValueError: If `output_tokens` is not positive.
        """
        return await asyncio.to_thread(
            self.reserve,
            system=system,
            user=user,
            output_tokens=output_tokens,
        )


class PostgresTokenBudget:
    """Postgres-backed token budget for horizontally scaled workers.

    A budget either owns a pool it opens from `dsn`, or borrows a `pool`
    built by :meth:`shared_pool` that many budgets use at once. Only an owned
    pool is closed by :meth:`close`.
    """

    SCHEMA: ClassVar[tuple[str, ...]] = (
        "CREATE TABLE IF NOT EXISTS methodos_token_budgets ("
        "key TEXT PRIMARY KEY, consumed_tokens BIGINT NOT NULL, "
        "consumed_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0)",
        "ALTER TABLE methodos_token_budgets ADD COLUMN IF NOT EXISTS "
        "consumed_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0",
    )

    def __init__(
        self,
        *,
        key: str,
        max_total_tokens: int,
        max_input_tokens: int,
        pricing: TokenPricing | None = None,
        dsn: str | None = None,
        pool: PostgresPool | None = None,
        min_size: int = 1,
        max_size: int = 10,
    ) -> None:
        """Configure a lazy pooled budget store.

        Args:
            key: Budget identity, shared by every worker using it.
            max_total_tokens: Cumulative token ceiling.
            max_input_tokens: Per-request input-token ceiling.
            pricing: Optional pricing with a cumulative cost ceiling.
            dsn: Postgres connection string of a pool this budget owns.
            pool: A pool from :meth:`shared_pool` to borrow instead; the
                caller closes it.
            min_size: Minimum size of an owned pool.
            max_size: Maximum size of an owned pool.

        Raises:
            ValueError: If `key` is empty, a limit is not positive, not
                exactly one of `dsn` and `pool` is given or the pool settings
                are invalid.
        """
        if not key:
            raise ValueError("key must not be empty")
        self.limits = TokenLimits(
            max_total_tokens=max_total_tokens,
            max_input_tokens=max_input_tokens,
            pricing=pricing,
        )
        self.owns_pool = pool is None
        if dsn is not None and pool is None:
            pool = self.shared_pool(dsn=dsn, min_size=min_size, max_size=max_size)
        elif dsn is not None or pool is None:
            raise ValueError("pass exactly one of dsn or pool")
        self.postgres = pool
        self.key = key
        self.consumed_tokens = 0
        self.consumed_cost_usd = 0.0

    @classmethod
    def shared_pool(cls, *, dsn: str, min_size: int = 1, max_size: int = 10) -> PostgresPool:
        """Build a lazy pool that creates the budget table and serves many budgets.

        Args:
            dsn: Postgres connection string.
            min_size: Minimum pool size.
            max_size: Maximum pool size.

        Returns:
            The unopened pool; its owner closes it.

        Raises:
            ValueError: If the DSN is blank or the pool sizes are invalid.
        """
        return PostgresPool(dsn=dsn, min_size=min_size, max_size=max_size, statements=cls.SCHEMA)

    async def close(self) -> None:
        """Close the connection pool when this budget owns it."""
        if self.owns_pool:
            await self.postgres.close()

    def budget_for(self, scope: str | None) -> TokenBudget:
        """Return this budget; an unscoped budget covers every scope.

        Args:
            scope: Ignored request scope.

        Returns:
            This budget.
        """
        del scope
        return self

    async def reserve_async(self, *, system: str, user: str, output_tokens: int) -> int:
        """Atomically reserve a Postgres-backed token budget.

        Args:
            system: System prompt text.
            user: User prompt text.
            output_tokens: Maximum output tokens for the request.

        Returns:
            The estimated input tokens.

        Raises:
            BudgetExceededError: If the request would exceed a limit.
            ValueError: If `output_tokens` is not positive.
        """
        input_tokens = self.limits.input_tokens(
            system=system, user=user, output_tokens=output_tokens
        )
        requested = input_tokens + output_tokens
        request_cost = self.limits.cost(input_tokens=input_tokens, output_tokens=output_tokens)
        max_cost = self.limits.max_cost_usd
        if requested > self.limits.max_total_tokens or request_cost > max_cost:
            raise BudgetExceededError.detected(
                "LLM cumulative token budget exceeded for Postgres-backed budget",
                limit="total_tokens_or_cost_usd",
                backend="postgres",
                key=self.key,
                requested_tokens=requested,
            )
        pool = await self.postgres.open()
        async with pool.acquire() as connection:
            row = await connection.fetchrow(
                "INSERT INTO methodos_token_budgets (key, consumed_tokens, consumed_cost_usd) "
                "VALUES ($1, $2, $4) ON CONFLICT (key) DO UPDATE SET "
                "consumed_tokens = methodos_token_budgets.consumed_tokens + $2, "
                "consumed_cost_usd = methodos_token_budgets.consumed_cost_usd + $4 "
                "WHERE methodos_token_budgets.consumed_tokens + $2 <= $3 "
                "AND methodos_token_budgets.consumed_cost_usd + $4 <= $5 "
                "RETURNING consumed_tokens",
                self.key,
                requested,
                self.limits.max_total_tokens,
                request_cost,
                max_cost,
            )
        if row is None:
            raise BudgetExceededError.detected(
                "LLM cumulative token budget exceeded for Postgres-backed budget",
                limit="total_tokens_or_cost_usd",
                backend="postgres",
                key=self.key,
                requested_tokens=requested,
            )
        self.consumed_tokens = int(row["consumed_tokens"])
        self.consumed_cost_usd += request_cost
        logger.debug(
            "token_budget_reserved",
            backend="postgres",
            key=self.key,
            requested_tokens=requested,
            consumed_tokens=self.consumed_tokens,
        )
        return input_tokens


class ScopedTokenBudget:
    """Route token reservations to one budget per validated scope.

    The factory can return an in-process :class:`InMemoryTokenBudget` or a
    durable implementation such as :class:`SQLiteTokenBudget`. The latter makes
    the scope shared across workers when the factory derives all budgets from
    the same database. Scope is deliberately explicit so graph-level quotas
    cannot accidentally fall back to a tenant-wide bucket.
    """

    def __init__(self, budget_factory: BudgetFactory) -> None:
        """Initialize a lazy scoped budget factory.

        Args:
            budget_factory: Builds the budget for one scope and owns any
                resources the scoped budgets share.
        """
        self.budget_factory = budget_factory
        self.budgets: dict[str, TokenBudget] = {}

    def budget_for(self, scope: str | None) -> TokenBudget:
        """Return the stable budget instance for a non-empty scope.

        Args:
            scope: The request scope; required.

        Returns:
            The budget dedicated to `scope`.

        Raises:
            BudgetExceededError: If `scope` is None.
            ValueError: If `scope` is empty or blank.
        """
        if scope is None:
            raise BudgetExceededError("scoped LLM budget requires an explicit budget_scope")
        if not scope or not scope.strip():
            raise ValueError("scope must not be empty")
        if scope not in self.budgets:
            self.budgets[scope] = self.budget_factory(scope)
            logger.info("scoped_token_budget_created", scope=scope)
        return self.budgets[scope]

    async def reserve_async(self, *, system: str, user: str, output_tokens: int) -> int:
        """Reject an unscoped reservation; reserve through :meth:`budget_for`.

        Args:
            system: System prompt text.
            user: User prompt text.
            output_tokens: Maximum output tokens for the request.

        Returns:
            Never returns; the call always raises.

        Raises:
            BudgetExceededError: Always, because a scoped budget needs an
                explicit scope.
        """
        return await self.budget_for(None).reserve_async(
            system=system, user=user, output_tokens=output_tokens
        )

    async def close(self) -> None:
        """Close every scoped budget, forget them, then close the factory."""
        for budget in self.budgets.values():
            await budget.close()
        logger.info("scoped_token_budgets_closed", scope_count=len(self.budgets))
        self.budgets.clear()
        await self.budget_factory.close()

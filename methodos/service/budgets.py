"""Durable per-scope token budgets for the default service LLM client.

`ScopedBudgetFactory.scoped_budget(settings, repo)` returns a
`ScopedTokenBudget` whose per-scope budgets live in the same database as
the graph repository, so every worker shares one quota. Postgres scopes
share one connection pool, which the factory owns and closes once.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import structlog

from methodos.llm import (
    PostgresTokenBudget,
    ScopedTokenBudget,
    SQLiteTokenBudget,
    TokenBudget,
    TokenPricing,
)
from methodos.service.settings import TokenBudgetSettings
from methodos.storage import PostgresRepository, Repository, SQLiteRepository
from methodos.storage.backends import PostgresPool

__all__ = [
    "PostgresScopedBudgetFactory",
    "ScopedBudgetFactory",
    "SqliteScopedBudgetFactory",
]

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class ScopedBudgetFactory:
    """Builds the durable budget of one scope.

    Attributes:
        max_total_tokens: Cumulative token ceiling per scope.
        max_input_tokens: Per-request input-token ceiling.
        pricing: Optional pricing with a cumulative cost ceiling.
    """

    max_total_tokens: int
    max_input_tokens: int
    pricing: TokenPricing | None = None

    @staticmethod
    def key(scope: str) -> str:
        """Return the budget identity of `scope`.

        Args:
            scope: Budget scope, such as `tenant:graph`.

        Returns:
            The durable budget key.
        """
        return f"llm:{scope}"

    def __call__(self, scope: str) -> TokenBudget:
        """Build the budget of `scope`.

        Args:
            scope: Budget scope, such as `tenant:graph`.

        Returns:
            The budget.

        Raises:
            NotImplementedError: Always; subclasses choose the backend.
        """
        raise NotImplementedError

    async def close(self) -> None:
        """Release nothing; subclasses close resources their budgets share."""

    @classmethod
    def scoped_budget(
        cls, settings: TokenBudgetSettings, repo: Repository
    ) -> ScopedTokenBudget | None:
        """Return a scoped budget backed by the repository's database.

        Args:
            settings: Token budget settings.
            repo: The service repository.

        Returns:
            The scoped budget, or `None` when budgets are not configured.

        Raises:
            ValueError: When the settings are incomplete or the repository
                cannot share quota across workers.
        """
        limits = settings.limits()
        if limits is None:
            return None
        total, maximum_input = limits
        pricing = settings.pricing()
        factory: ScopedBudgetFactory
        if isinstance(repo, SQLiteRepository):
            factory = SqliteScopedBudgetFactory(
                database_path=repo.db_path,
                max_total_tokens=total,
                max_input_tokens=maximum_input,
                pricing=pricing,
            )
        elif isinstance(repo, PostgresRepository):
            factory = PostgresScopedBudgetFactory(
                pool=PostgresTokenBudget.shared_pool(dsn=repo.dsn),
                max_total_tokens=total,
                max_input_tokens=maximum_input,
                pricing=pricing,
            )
        else:
            raise ValueError(
                "durable token budgets require PGRAPH_BACKEND=sqlite or postgres; "
                "filesystem does not provide shared quota enforcement"
            )
        logger.info(
            "token_budget_configured",
            backend=type(repo).__name__,
            max_total_tokens=total,
            max_input_tokens=maximum_input,
            priced=pricing is not None,
        )
        return ScopedTokenBudget(factory)


@dataclass(frozen=True, slots=True, kw_only=True)
class SqliteScopedBudgetFactory(ScopedBudgetFactory):
    """Builds per-scope budgets in the repository's SQLite database.

    Attributes:
        database_path: SQLite database file.
    """

    database_path: Path

    def __call__(self, scope: str) -> TokenBudget:
        """Build the SQLite budget of `scope`.

        Args:
            scope: Budget scope.

        Returns:
            The budget.
        """
        return SQLiteTokenBudget(
            database_path=self.database_path,
            key=self.key(scope),
            max_total_tokens=self.max_total_tokens,
            max_input_tokens=self.max_input_tokens,
            pricing=self.pricing,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class PostgresScopedBudgetFactory(ScopedBudgetFactory):
    """Builds per-scope budgets in the repository's Postgres database.

    Every scope borrows the one pool the factory owns, so connections do not
    grow with the number of scopes.

    Attributes:
        pool: Pool from `PostgresTokenBudget.shared_pool` shared by every scope.
    """

    pool: PostgresPool

    def __call__(self, scope: str) -> TokenBudget:
        """Build the Postgres budget of `scope` on the shared pool.

        Args:
            scope: Budget scope.

        Returns:
            The budget.
        """
        return PostgresTokenBudget(
            pool=self.pool,
            key=self.key(scope),
            max_total_tokens=self.max_total_tokens,
            max_input_tokens=self.max_input_tokens,
            pricing=self.pricing,
        )

    async def close(self) -> None:
        """Close the shared pool once every scoped budget is done with it."""
        await self.pool.close()

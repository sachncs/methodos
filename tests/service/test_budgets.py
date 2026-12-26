"""Tests for the scoped budget factories in `methodos.service.budgets`."""

from __future__ import annotations

import pytest

from methodos.llm import PostgresTokenBudget, ScopedTokenBudget
from methodos.service.budgets import PostgresScopedBudgetFactory, ScopedBudgetFactory
from methodos.service.settings import TokenBudgetSettings
from methodos.storage import PostgresRepository


class TestPostgresScopedBudgetFactory:
    LIMITS = TokenBudgetSettings(max_total_tokens=100, max_input_tokens=40)
    DSN = "postgresql://methodos@localhost:1/unused"

    def test_every_scope_borrows_the_factory_pool(self) -> None:
        scoped = ScopedBudgetFactory.scoped_budget(self.LIMITS, PostgresRepository(dsn=self.DSN))
        assert isinstance(scoped, ScopedTokenBudget)
        factory = scoped.budget_factory
        assert isinstance(factory, PostgresScopedBudgetFactory)
        budgets = [scoped.budget_for(scope) for scope in ("acme:g1", "acme:g2", "beta:g1")]
        for budget in budgets:
            assert isinstance(budget, PostgresTokenBudget)
            assert budget.postgres is factory.pool
            assert not budget.owns_pool
        assert factory.pool.statements == PostgresTokenBudget.SCHEMA

    async def test_closing_the_scoped_budget_closes_the_shared_pool_once(self) -> None:
        factory = PostgresScopedBudgetFactory(
            pool=PostgresTokenBudget.shared_pool(dsn=self.DSN),
            max_total_tokens=10,
            max_input_tokens=10,
        )
        scoped = ScopedTokenBudget(factory)
        scoped.budget_for("acme:g1")
        await scoped.close()
        assert not scoped.budgets
        assert factory.pool.pool is None


class TestPostgresTokenBudgetPoolOwnership:
    def test_requires_exactly_one_of_dsn_and_pool(self) -> None:
        pool = PostgresTokenBudget.shared_pool(dsn="postgresql://methodos@localhost:1/unused")
        with pytest.raises(ValueError, match="exactly one of dsn or pool"):
            PostgresTokenBudget(key="k", max_total_tokens=1, max_input_tokens=1)
        with pytest.raises(ValueError, match="exactly one of dsn or pool"):
            PostgresTokenBudget(
                key="k", max_total_tokens=1, max_input_tokens=1, dsn=pool.dsn, pool=pool
            )

    def test_a_dsn_budget_owns_its_pool(self) -> None:
        budget = PostgresTokenBudget(
            key="k", max_total_tokens=1, max_input_tokens=1, dsn="postgresql://h/db"
        )
        assert budget.owns_pool
        assert budget.postgres.statements == PostgresTokenBudget.SCHEMA

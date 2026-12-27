"""Tests for `methodos.llm`."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import litellm
import pytest
from pydantic import BaseModel

import methodos.llm.client as client_module
from methodos.llm import (
    BudgetExceededError,
    CircuitBreaker,
    CircuitOpenError,
    FailoverLLMClient,
    InMemoryCircuitBreaker,
    InMemoryTokenBudget,
    LiteLLMClient,
    LLMClient,
    LLMError,
    RetryPolicy,
    ScopedTokenBudget,
    SQLiteCircuitBreaker,
    SQLiteTokenBudget,
    TokenBudget,
    TokenLimits,
    TokenPricing,
)
from methodos.llm.breaker import BreakerDecision, BreakerPolicy, BreakerState
from methodos.llm.client import CompletionUsage


class SimpleSchema(BaseModel):
    """Sample Pydantic schema for structured-output tests."""

    answer: str
    confidence: float


class UnauthorizedError(Exception):
    """Provider error carrying a permanent HTTP status."""

    status_code = 401


class TooManyRequestsError(Exception):
    """Provider error carrying a transient HTTP status."""

    status_code = 429


class RetryHintError(RuntimeError):
    """Provider error carrying response headers and an optional status."""

    def __init__(self, message: str, *, headers: dict[str, str], status_code: int = 0) -> None:
        super().__init__(message)
        self.headers = headers
        if status_code:
            self.status_code = status_code


class FixedClock:
    """Callable replacement for `time.time` returning a fixed instant."""

    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class RecordingSleep:
    """Callable replacement for `asyncio.sleep` that records delays."""

    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


class ScriptedCompletion:
    """Stand-in for `litellm.acompletion` that replays scripted outcomes."""

    def __init__(
        self,
        *,
        responses: list[dict[str, Any]] | None = None,
        exceptions: list[Exception] | None = None,
    ) -> None:
        self.responses = list(responses or [])
        self.exceptions = list(exceptions or [])
        self.calls: list[dict[str, Any]] = []

    @staticmethod
    def response(content: object) -> dict[str, Any]:
        """Return a litellm-shaped response carrying `content`."""
        return {"choices": [{"message": {"content": content}}]}

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        if self.exceptions:
            raise self.exceptions.pop(0)
        if self.responses:
            return self.responses.pop(0)
        return self.response("default")


class BlockingCompletion:
    """Stand-in for `litellm.acompletion` that never returns."""

    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        self.started.set()
        await asyncio.Event().wait()
        return ScriptedCompletion.response("never")


class LitellmModuleDouble:
    """Module-shaped double for monkeypatching `litellm` in the client module."""

    def __init__(
        self,
        acompletion: ScriptedCompletion | BlockingCompletion,
        model_cost: dict[str, dict[str, float]] | None = None,
    ) -> None:
        self.acompletion = acompletion
        self.model_cost = model_cost or {}


class StubClient:
    """Small protocol-compatible provider double."""

    def __init__(self, result: str | None = None, error: LLMError | None = None) -> None:
        self.result = result
        self.error = error
        self.calls = 0
        self.scope: str | None = None
        self.closed = False

    async def complete(
        self,
        *,
        system: str,
        user: str,
        json_schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
        budget_scope: str | None = None,
    ) -> str:
        del system, user, json_schema, temperature
        self.calls += 1
        self.scope = budget_scope
        if self.error is not None:
            raise self.error
        assert self.result is not None
        return self.result

    async def close(self) -> None:
        self.closed = True


class BrokenClient:
    """Provider double that raises a programming error, even when closed."""

    async def complete(self, **kwargs: Any) -> str:
        del kwargs
        raise ValueError("bug")

    async def close(self) -> None:
        raise ValueError("close bug")


class RecordingBreaker:
    """Circuit-breaker double counting recorded outcomes."""

    def __init__(self) -> None:
        self.successes = 0
        self.failures = 0
        self.closed = False

    async def allow_request_async(self) -> bool:
        return True

    async def record_success_async(self) -> None:
        self.successes += 1

    async def record_failure_async(self) -> None:
        self.failures += 1

    async def close(self) -> None:
        self.closed = True


class ClosableBudget:
    """Budget double that records whether it was closed."""

    def __init__(self) -> None:
        self.closed = False

    async def reserve_async(self, *, system: str, user: str, output_tokens: int) -> int:
        del system, user, output_tokens
        return 1

    def budget_for(self, scope: str | None) -> TokenBudget:
        del scope
        return self

    async def close(self) -> None:
        self.closed = True


class InMemoryBudgetFactory:
    """Scoped-budget factory building small in-memory budgets."""

    def __init__(self) -> None:
        self.created: dict[str, InMemoryTokenBudget] = {}

    def __call__(self, scope: str) -> TokenBudget:
        self.created[scope] = InMemoryTokenBudget(max_total_tokens=10, max_input_tokens=10)
        return self.created[scope]

    async def close(self) -> None:
        self.created.clear()


class SQLiteBudgetFactory:
    """Scoped-budget factory building SQLite budgets keyed by scope."""

    def __init__(self, database: Path) -> None:
        self.database = database

    def __call__(self, scope: str) -> TokenBudget:
        return SQLiteTokenBudget(
            database_path=self.database,
            key=scope,
            max_total_tokens=10,
            max_input_tokens=10,
        )

    async def close(self) -> None:
        pass


class SharedBudgetFactory:
    """Scoped-budget factory returning one pre-built budget."""

    def __init__(self, budget: TokenBudget) -> None:
        self.budget = budget
        self.closed = False

    def __call__(self, scope: str) -> TokenBudget:
        del scope
        return self.budget

    async def close(self) -> None:
        self.closed = True


class TestCompletionUsage:
    def test_reads_usage_and_prices_it(self) -> None:
        usage = CompletionUsage.from_response(
            {"usage": {"prompt_tokens": 1000, "completion_tokens": 10}}
        )
        assert (usage.input_tokens, usage.output_tokens) == (1000, 10)
        prices = {"input_cost_per_token": 0.001, "output_cost_per_token": 0.01}
        assert usage.cost_usd(prices) == pytest.approx(1.1)
        assert usage.cost_usd(None) is None

    def test_missing_usage_has_no_cost(self) -> None:
        usage = CompletionUsage.from_response({"choices": []})
        assert (usage.input_tokens, usage.output_tokens) == (None, None)
        assert usage.cost_usd({"input_cost_per_token": 1.0}) is None


class TestTokenPricing:
    def test_estimates_request_cost(self) -> None:
        pricing = TokenPricing(
            max_total_cost_usd=0.001,
            input_cost_per_1k_usd=0.5,
            output_cost_per_1k_usd=1.0,
        )
        assert pricing.estimate(input_tokens=2, output_tokens=5) == pytest.approx(0.006)

    def test_validates_values(self) -> None:
        with pytest.raises(ValueError, match="max_total_cost_usd"):
            TokenPricing(max_total_cost_usd=0, input_cost_per_1k_usd=1, output_cost_per_1k_usd=1)
        with pytest.raises(ValueError, match="non-negative"):
            TokenPricing(max_total_cost_usd=1, input_cost_per_1k_usd=-1, output_cost_per_1k_usd=1)


class TestTokenLimits:
    def test_validates_limits(self) -> None:
        with pytest.raises(ValueError, match="max_total_tokens"):
            TokenLimits(max_total_tokens=0, max_input_tokens=1)
        with pytest.raises(ValueError, match="max_input_tokens"):
            TokenLimits(max_total_tokens=1, max_input_tokens=0)

    def test_cost_is_zero_and_ceiling_infinite_without_pricing(self) -> None:
        limits = TokenLimits(max_total_tokens=10, max_input_tokens=10)
        assert limits.cost(input_tokens=5, output_tokens=5) == 0.0
        assert limits.max_cost_usd == float("inf")


class TestInMemoryTokenBudget:
    def test_validates_and_accounts(self) -> None:
        with pytest.raises(ValueError, match="max_total_tokens"):
            InMemoryTokenBudget(max_total_tokens=0, max_input_tokens=10)
        budget = InMemoryTokenBudget(max_total_tokens=20, max_input_tokens=10)
        assert budget.reserve(system="1234", user="1234", output_tokens=5) == 2
        assert budget.consumed_tokens == 7
        with pytest.raises(BudgetExceededError, match="cumulative"):
            budget.reserve(system="1234", user="1234", output_tokens=14)

    def test_rejects_large_input(self) -> None:
        budget = InMemoryTokenBudget(max_total_tokens=100, max_input_tokens=2)
        with pytest.raises(BudgetExceededError, match="input"):
            budget.reserve(system="123456789", user="u", output_tokens=1)

    def test_enforces_pricing_ceiling(self) -> None:
        pricing = TokenPricing(
            max_total_cost_usd=0.001,
            input_cost_per_1k_usd=0.5,
            output_cost_per_1k_usd=1.0,
        )
        budget = InMemoryTokenBudget(max_total_tokens=100, max_input_tokens=100, pricing=pricing)
        with pytest.raises(BudgetExceededError, match="cost"):
            budget.reserve(system="1234", user="1234", output_tokens=5)

    async def test_covers_every_scope_and_owns_no_resources(self) -> None:
        budget = InMemoryTokenBudget(max_total_tokens=10, max_input_tokens=10)
        assert budget.budget_for("tenant:graph") is budget
        assert budget.budget_for(None) is budget
        assert await budget.reserve_async(system="1234", user="1234", output_tokens=1) == 2
        await budget.close()


class TestSQLiteTokenBudget:
    def test_persists_and_scopes_keys(self, tmp_path: Path) -> None:
        database = tmp_path / "token-budget.db"
        first = SQLiteTokenBudget(
            database_path=database,
            key="tenant-a",
            max_total_tokens=10,
            max_input_tokens=10,
        )
        assert first.reserve(system="1234", user="1234", output_tokens=5) == 2

        reopened = SQLiteTokenBudget(
            database_path=database,
            key="tenant-a",
            max_total_tokens=10,
            max_input_tokens=10,
        )
        with pytest.raises(BudgetExceededError, match="cumulative"):
            reopened.reserve(system="1234", user="1234", output_tokens=5)

        other_tenant = SQLiteTokenBudget(
            database_path=database,
            key="tenant-b",
            max_total_tokens=10,
            max_input_tokens=10,
        )
        assert other_tenant.reserve(system="1234", user="1234", output_tokens=5) == 2

    def test_persists_pricing_ceiling(self, tmp_path: Path) -> None:
        database = tmp_path / "priced-token-budget.db"
        pricing = TokenPricing(
            max_total_cost_usd=0.01,
            input_cost_per_1k_usd=1.0,
            output_cost_per_1k_usd=1.0,
        )
        first = SQLiteTokenBudget(
            database_path=database,
            key="tenant-a",
            max_total_tokens=100,
            max_input_tokens=100,
            pricing=pricing,
        )
        first.reserve(system="1234", user="1234", output_tokens=5)
        reopened = SQLiteTokenBudget(
            database_path=database,
            key="tenant-a",
            max_total_tokens=100,
            max_input_tokens=100,
            pricing=pricing,
        )
        with pytest.raises(BudgetExceededError, match="cost"):
            reopened.reserve(system="1234", user="1234", output_tokens=5)

    def test_validates_key_and_request(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="key must not be empty"):
            SQLiteTokenBudget(
                database_path=tmp_path / "invalid-key.db",
                key="",
                max_total_tokens=10,
                max_input_tokens=10,
            )
        budget = SQLiteTokenBudget(
            database_path=tmp_path / "invalid-request.db",
            key="tenant-a",
            max_total_tokens=10,
            max_input_tokens=2,
        )
        with pytest.raises(BudgetExceededError, match="input"):
            budget.reserve(system="123456789", user="u", output_tokens=1)
        with pytest.raises(ValueError, match="output_tokens"):
            budget.reserve(system="1", user="1", output_tokens=0)

    async def test_concurrent_reservations_are_atomic(self, tmp_path: Path) -> None:
        database = tmp_path / "concurrent-token-budget.db"
        budgets = [
            SQLiteTokenBudget(
                database_path=database,
                key="tenant-a",
                max_total_tokens=10,
                max_input_tokens=10,
            )
            for _ in range(8)
        ]
        outcomes = await asyncio.gather(
            *(
                asyncio.to_thread(budget.reserve, system="1234", user="1234", output_tokens=5)
                for budget in budgets
            ),
            return_exceptions=True,
        )
        assert sum(not isinstance(outcome, BudgetExceededError) for outcome in outcomes) == 1

    async def test_supports_async_reservation(self, tmp_path: Path) -> None:
        budget = SQLiteTokenBudget(
            database_path=tmp_path / "async-token-budget.db",
            key="tenant-a",
            max_total_tokens=10,
            max_input_tokens=10,
        )
        assert await budget.reserve_async(system="1234", user="1234", output_tokens=5) == 2


class TestScopedTokenBudget:
    async def test_isolates_graph_scopes(self) -> None:
        factory = InMemoryBudgetFactory()
        budget = ScopedTokenBudget(factory)
        for scope in ("tenant-a:graph-a", "tenant-a:graph-b"):
            assert (
                await budget.budget_for(scope).reserve_async(
                    system="1234", user="1234", output_tokens=5
                )
                == 2
            )
        assert set(factory.created) == {"tenant-a:graph-a", "tenant-a:graph-b"}
        assert budget.budget_for("tenant-a:graph-a") is factory.created["tenant-a:graph-a"]
        with pytest.raises(ValueError, match="scope must not be empty"):
            budget.budget_for(" ")

    async def test_rejects_unscoped_reservations(self) -> None:
        budget = ScopedTokenBudget(InMemoryBudgetFactory())
        with pytest.raises(BudgetExceededError, match="explicit budget_scope"):
            await budget.reserve_async(system="1234", user="1234", output_tokens=1)

    async def test_supports_durable_budgets(self, tmp_path: Path) -> None:
        budget = ScopedTokenBudget(SQLiteBudgetFactory(tmp_path / "scoped-token-budget.db"))
        assert (
            await budget.budget_for("tenant-a:graph-a").reserve_async(
                system="1234", user="1234", output_tokens=5
            )
            == 2
        )

    async def test_scoped_budget_and_llm_client_close_owned_resources(self) -> None:
        owned = ClosableBudget()
        factory = SharedBudgetFactory(owned)
        scoped = ScopedTokenBudget(factory)
        await scoped.budget_for("tenant:graph").reserve_async(system="s", user="u", output_tokens=1)
        breaker = RecordingBreaker()
        client = LiteLLMClient(model="test-model", budget=scoped, circuit_breaker=breaker)
        await client.close()
        assert owned.closed
        assert breaker.closed
        assert factory.closed, "the factory's shared resources are released once"
        assert not scoped.budgets

    async def test_breakers_without_resources_close_cleanly(self, tmp_path: Path) -> None:
        await InMemoryCircuitBreaker().close()
        await SQLiteCircuitBreaker(database_path=tmp_path / "circuit.db", key="k").close()
        await LiteLLMClient(model="test-model").close()


class TestRetryPolicy:
    def test_validates_settings(self) -> None:
        with pytest.raises(ValueError, match="max_retries"):
            RetryPolicy(max_retries=-1)
        with pytest.raises(ValueError, match="retry_backoff_seconds"):
            RetryPolicy(backoff_seconds=-1)
        with pytest.raises(ValueError, match="max_retry_backoff_seconds"):
            RetryPolicy(max_backoff_seconds=0.1)

    def test_retry_after_accepts_http_date(self, monkeypatch: pytest.MonkeyPatch) -> None:
        error = RetryHintError(
            "rate limited", headers={"Retry-After": "Thu, 01 Jan 1970 00:00:10 GMT"}
        )
        monkeypatch.setattr(time, "time", FixedClock(0.0))
        assert RetryPolicy.retry_after_seconds(error) == 10.0

    def test_retry_after_rejects_malformed_http_date(self) -> None:
        error = RetryHintError("rate limited", headers={"Retry-After": "not-a-date"})
        assert RetryPolicy.retry_after_seconds(error) is None

    def test_delay_is_exponential_and_bounded(self) -> None:
        policy = RetryPolicy(max_retries=5, backoff_seconds=1.0, max_backoff_seconds=3.0)
        error = RuntimeError("transient")
        assert [policy.delay(error, attempt) for attempt in range(4)] == [1.0, 2.0, 3.0, 3.0]
        assert policy.should_wait(4)
        assert not policy.should_wait(5)

    def test_distinguishes_transient_and_permanent_errors(self) -> None:
        policy = RetryPolicy()
        assert not policy.is_retryable(UnauthorizedError())
        assert policy.is_retryable(TooManyRequestsError())
        assert policy.is_retryable(TimeoutError())
        for name, retryable in (
            ("APIConnectionError", True),
            ("RateLimitError", True),
            ("AuthenticationError", False),
            ("BadRequestError", False),
        ):
            error_class = cast(type[Exception], getattr(litellm, name))
            assert policy.is_retryable(error_class("x", "test", "m")) is retryable


class TestFailoverLLMClient:
    def test_requires_a_provider(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            FailoverLLMClient([])

    async def test_uses_next_provider_after_llm_failure(self) -> None:
        first = StubClient(error=LLMError("primary unavailable"))
        second = StubClient(result="recovered")
        client = FailoverLLMClient([first, second])

        assert await client.complete(system="s", user="u") == "recovered"
        assert first.calls == 1
        assert second.calls == 1

    async def test_preserves_budget_scope(self) -> None:
        provider = StubClient(result="scoped")
        client = FailoverLLMClient([provider])
        assert await client.complete(system="s", user="u", budget_scope="tenant:graph") == "scoped"
        assert provider.scope == "tenant:graph"

    async def test_reports_all_provider_failures(self) -> None:
        first = StubClient(error=LLMError("primary unavailable"))
        second = StubClient(error=LLMError("backup unavailable"))
        client = FailoverLLMClient([first, second])

        with pytest.raises(LLMError, match="all 2 LLM providers failed") as excinfo:
            await client.complete(system="s", user="u")
        assert "primary unavailable" in "\n".join(excinfo.value.__notes__ or [])
        assert "backup unavailable" in "\n".join(excinfo.value.__notes__ or [])

    async def test_close_closes_every_provider(self) -> None:
        first = StubClient(result="a")
        second = StubClient(result="b")
        await FailoverLLMClient([first, second]).close()
        assert first.closed
        assert second.closed

    async def test_close_reaches_later_providers_after_a_failure(self) -> None:
        backup = StubClient(result="unused")
        with pytest.raises(ExceptionGroup) as excinfo:
            await FailoverLLMClient([BrokenClient(), backup]).close()
        assert backup.closed
        assert [str(error) for error in excinfo.value.exceptions] == ["close bug"]

    async def test_does_not_swallow_programming_errors(self) -> None:
        backup = StubClient(result="unused")
        client = FailoverLLMClient([BrokenClient(), backup])
        with pytest.raises(ValueError, match="bug"):
            await client.complete(system="s", user="u")
        assert backup.calls == 0


class TestCircuitBreaker:
    async def test_opens_and_recovers(self) -> None:
        """Repeated provider failures shed work, then permit a recovery probe."""
        breaker = InMemoryCircuitBreaker(failure_threshold=2, recovery_seconds=5.0)
        await breaker.record_failure_async()
        assert await breaker.allow_request_async()
        await breaker.record_failure_async()
        assert not await breaker.allow_request_async()
        breaker.opened_at = time.monotonic() - 6.0
        assert await breaker.allow_request_async()
        await breaker.record_success_async()
        assert await breaker.allow_request_async()
        assert await breaker.allow_request_async()
        assert breaker.failure_count == 0

    def test_rejects_invalid_configuration(self) -> None:
        with pytest.raises(ValueError, match="failure_threshold"):
            InMemoryCircuitBreaker(failure_threshold=0)
        with pytest.raises(ValueError, match="recovery_seconds"):
            InMemoryCircuitBreaker(recovery_seconds=0)

    async def test_half_open_admits_a_single_probe(self) -> None:
        breaker = InMemoryCircuitBreaker(failure_threshold=1, recovery_seconds=5.0)
        await breaker.record_failure_async()
        breaker.opened_at = time.monotonic() - 6.0
        results = await asyncio.gather(*(breaker.allow_request_async() for _ in range(8)))
        assert results.count(True) == 1
        breaker.probe_until = time.monotonic() - 1.0
        assert await breaker.allow_request_async(), "an abandoned probe lease expires"

    def test_implementations_satisfy_the_protocol(self, tmp_path: Path) -> None:
        assert isinstance(InMemoryCircuitBreaker(), CircuitBreaker)
        assert isinstance(RecordingBreaker(), CircuitBreaker)
        assert isinstance(
            SQLiteCircuitBreaker(database_path=tmp_path / "circuit.db", key="k"),
            CircuitBreaker,
        )


class TestBreakerPolicy:
    def test_rejects_invalid_configuration(self) -> None:
        with pytest.raises(ValueError, match="failure_threshold"):
            BreakerPolicy(failure_threshold=0)
        with pytest.raises(ValueError, match="recovery_seconds"):
            BreakerPolicy(recovery_seconds=0)

    def test_transitions(self) -> None:
        policy = BreakerPolicy(failure_threshold=2, recovery_seconds=10.0)
        closed = BreakerState()
        assert policy.admit(closed, 0.0) == BreakerDecision(allowed=True, state=closed)
        once = policy.after_failure(closed, 1.0)
        assert once == BreakerState(failure_count=1)
        opened = policy.after_failure(once, 2.0)
        assert opened == BreakerState(failure_count=2, opened_at=2.0)
        assert not policy.admit(opened, 11.9).allowed
        probe = policy.admit(opened, 12.0)
        assert probe == BreakerDecision(
            allowed=True,
            state=BreakerState(failure_count=2, opened_at=2.0, probe_until=22.0),
            half_opened=True,
        )
        assert not policy.admit(probe.state, 21.9).allowed
        assert policy.admit(probe.state, 22.0).half_opened
        assert policy.after_success() == closed


class TestSQLiteCircuitBreaker:
    async def test_serializes_half_open_probes(self, tmp_path: Path) -> None:
        breaker = SQLiteCircuitBreaker(
            database_path=tmp_path / "circuit.db",
            key="provider-a",
            failure_threshold=1,
            recovery_seconds=30.0,
        )
        assert await breaker.allow_request_async()
        await breaker.record_failure_async()
        assert not await breaker.allow_request_async()
        with sqlite3.connect(tmp_path / "circuit.db") as connection:
            connection.execute(
                "UPDATE circuit_breakers SET opened_at = ?, probe_until = NULL WHERE key = ?",
                (0.0, "provider-a"),
            )
        outcomes = await asyncio.gather(
            breaker.allow_request_async(), breaker.allow_request_async()
        )
        assert sum(outcomes) == 1
        await breaker.record_success_async()
        assert await breaker.allow_request_async()


class TestLLMClientProtocol:
    def test_is_runtime_checkable(self) -> None:
        """`isinstance` against the protocol works because it is runtime-checkable."""
        assert isinstance(StubClient(result="ok"), LLMClient)

    def test_llm_error_is_runtime_error(self) -> None:
        """LLMError inherits RuntimeError so callers can catch broad."""
        assert issubclass(LLMError, RuntimeError)


class TestLiteLLMClientConstruction:
    def test_rejects_empty_model(self) -> None:
        with pytest.raises(ValueError, match="model must be a non-empty string"):
            LiteLLMClient(model="")

    def test_rejects_non_positive_timeout(self) -> None:
        with pytest.raises(ValueError, match="timeout_seconds must be positive"):
            LiteLLMClient(model="gpt-4o-mini", timeout_seconds=0)
        with pytest.raises(ValueError, match="timeout_seconds must be positive"):
            LiteLLMClient(model="gpt-4o-mini", timeout_seconds=-1)

    def test_rejects_negative_max_retries(self) -> None:
        with pytest.raises(ValueError, match="max_retries must be non-negative"):
            LiteLLMClient(model="gpt-4o-mini", max_retries=-1)

    def test_rejects_invalid_budget_settings(self) -> None:
        with pytest.raises(ValueError, match="retry_backoff_seconds"):
            LiteLLMClient(model="gpt-4o-mini", retry_backoff_seconds=-1)
        with pytest.raises(ValueError, match="max_output_tokens"):
            LiteLLMClient(model="gpt-4o-mini", max_output_tokens=0)
        with pytest.raises(ValueError, match="max_retry_backoff_seconds"):
            LiteLLMClient(model="gpt-4o-mini", max_retry_backoff_seconds=0.1)

    def test_exposes_model(self) -> None:
        client = LiteLLMClient(model="gpt-4o-mini")
        assert client.model == "gpt-4o-mini"

    async def test_requires_scope_for_scoped_budget(self) -> None:
        client = LiteLLMClient(
            model="test-model", budget=ScopedTokenBudget(InMemoryBudgetFactory())
        )
        with pytest.raises(BudgetExceededError, match="explicit budget_scope"):
            await client.complete(system="s", user="u")


class TestLiteLLMClientComplete:
    """`LiteLLMClient.complete` against a scripted `litellm.acompletion`."""

    @pytest.fixture
    def completion(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[ScriptedCompletion]:
        """Patch `litellm.acompletion` with a scripted, recording double."""
        scripted = ScriptedCompletion(responses=[ScriptedCompletion.response("ok")])
        self.install(monkeypatch, scripted)
        yield scripted

    @staticmethod
    def install(
        monkeypatch: pytest.MonkeyPatch, acompletion: ScriptedCompletion | BlockingCompletion
    ) -> None:
        """Route the client module's `litellm` to `acompletion`."""
        monkeypatch.setattr(client_module, "litellm", LitellmModuleDouble(acompletion))

    async def test_returns_content(self, completion: ScriptedCompletion) -> None:
        client = LiteLLMClient(model="gpt-4o-mini")
        assert await client.complete(system="s", user="u") == "ok"
        assert len(completion.calls) == 1
        call = completion.calls[0]
        assert call["model"] == "gpt-4o-mini"
        assert call["temperature"] == 0.0
        assert call["messages"] == [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
        ]

    async def test_records_success_on_circuit_breaker(self, completion: ScriptedCompletion) -> None:
        breaker = RecordingBreaker()
        client = LiteLLMClient(model="gpt-4o-mini", circuit_breaker=breaker)
        assert await client.complete(system="s", user="u") == "ok"
        assert (breaker.successes, breaker.failures) == (1, 0)

    async def test_records_failure_on_circuit_breaker(self, completion: ScriptedCompletion) -> None:
        completion.exceptions = [RuntimeError("provider down")]
        breaker = RecordingBreaker()
        client = LiteLLMClient(model="gpt-4o-mini", max_retries=0, circuit_breaker=breaker)
        with pytest.raises(LLMError):
            await client.complete(system="s", user="u")
        assert (breaker.successes, breaker.failures) == (0, 1)

    async def test_uses_durable_token_budget(
        self, completion: ScriptedCompletion, tmp_path: Path
    ) -> None:
        budget = SQLiteTokenBudget(
            database_path=tmp_path / "client-token-budget.db",
            key="tenant-a",
            max_total_tokens=10,
            max_input_tokens=10,
        )
        client = LiteLLMClient(model="gpt-4o-mini", max_output_tokens=5, budget=budget)
        assert await client.complete(system="s", user="u") == "ok"

    async def test_uses_scoped_token_budget(self, completion: ScriptedCompletion) -> None:
        budget = ScopedTokenBudget(InMemoryBudgetFactory())
        client = LiteLLMClient(model="gpt-4o-mini", max_output_tokens=5, budget=budget)
        assert await client.complete(system="s", user="u", budget_scope="tenant-a:graph-a") == "ok"

    async def test_enforces_shared_budget(self, completion: ScriptedCompletion) -> None:
        budget = InMemoryTokenBudget(max_total_tokens=10, max_input_tokens=10)
        client = LiteLLMClient(model="gpt-4o-mini", max_output_tokens=5, budget=budget)
        await client.complete(system="s", user="u")
        with pytest.raises(BudgetExceededError, match="cumulative"):
            await client.complete(system="s", user="u")
        assert len(completion.calls) == 1

    async def test_passes_api_key_and_base(self, completion: ScriptedCompletion) -> None:
        client = LiteLLMClient(
            model="anthropic/claude-sonnet-4-5",
            api_key="k",
            api_base="https://example.test/v1",
        )
        await client.complete(system="s", user="u")
        call = completion.calls[0]
        assert call["api_key"] == "k"
        assert call["api_base"] == "https://example.test/v1"
        assert call["timeout"] == 60.0

    async def test_includes_structured_output(self, completion: ScriptedCompletion) -> None:
        client = LiteLLMClient(model="gpt-4o-mini")
        await client.complete(system="s", user="u", json_schema=SimpleSchema)
        call = completion.calls[0]
        assert call["response_format"]["type"] == "json_schema"
        schema = call["response_format"]["json_schema"]
        assert schema["name"] == "SimpleSchema"
        assert "properties" in schema["schema"]

    async def test_retries_on_transient_failure(self, completion: ScriptedCompletion) -> None:
        """Two failures then success → returns the success without raising."""
        completion.exceptions = [RuntimeError("transient 1"), RuntimeError("transient 2")]
        completion.responses = [ScriptedCompletion.response("recovered")]
        client = LiteLLMClient(model="gpt-4o-mini", max_retries=3)
        assert await client.complete(system="s", user="u") == "recovered"
        assert len(completion.calls) == 3

    async def test_honors_bounded_retry_after_hint(
        self, completion: ScriptedCompletion, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sleep = RecordingSleep()
        monkeypatch.setattr(asyncio, "sleep", sleep)
        completion.exceptions = [
            RetryHintError("rate limited", headers={"Retry-After": "20"}, status_code=429)
        ]
        completion.responses = [ScriptedCompletion.response("recovered")]
        client = LiteLLMClient(
            model="gpt-4o-mini",
            max_retries=1,
            retry_backoff_seconds=0.25,
            max_retry_backoff_seconds=3.0,
        )
        assert await client.complete(system="s", user="u") == "recovered"
        assert sleep.delays == [3.0]

    async def test_raises_llm_error_after_exhausting_retries(
        self, completion: ScriptedCompletion
    ) -> None:
        """All retries fail → raises LLMError wrapping the last underlying error."""
        completion.exceptions = [RuntimeError("always fails") for _ in range(3)]
        client = LiteLLMClient(model="gpt-4o-mini", max_retries=2)
        with pytest.raises(LLMError) as excinfo:
            await client.complete(system="s", user="u")
        assert "failed after 3 attempts" in str(excinfo.value)
        assert isinstance(excinfo.value.__cause__, RuntimeError)
        assert "always fails" in str(excinfo.value.__cause__)

    async def test_sheds_calls_when_circuit_is_open(self, completion: ScriptedCompletion) -> None:
        breaker = InMemoryCircuitBreaker(failure_threshold=1, recovery_seconds=60.0)
        await breaker.record_failure_async()
        budget = InMemoryTokenBudget(max_total_tokens=100, max_input_tokens=10)
        client = LiteLLMClient(model="gpt-4o-mini", circuit_breaker=breaker, budget=budget)
        with pytest.raises(CircuitOpenError):
            await client.complete(system="s", user="u")
        assert completion.calls == []
        assert budget.consumed_tokens == 0, "a shed request is never charged"

    async def test_charges_every_dispatched_attempt(self, completion: ScriptedCompletion) -> None:
        completion.exceptions = [RuntimeError("transient 1"), RuntimeError("transient 2")]
        completion.responses = [ScriptedCompletion.response("recovered")]
        budget = InMemoryTokenBudget(max_total_tokens=100, max_input_tokens=10)
        client = LiteLLMClient(
            model="gpt-4o-mini", max_retries=3, max_output_tokens=5, budget=budget
        )
        assert await client.complete(system="s", user="u") == "recovered"
        assert budget.consumed_tokens == 3 * 7, "two empty messages cost 2, plus 5 output"

    async def test_stops_retrying_when_the_budget_runs_out(
        self, completion: ScriptedCompletion
    ) -> None:
        completion.exceptions = [RuntimeError("transient") for _ in range(3)]
        budget = InMemoryTokenBudget(max_total_tokens=14, max_input_tokens=10)
        client = LiteLLMClient(
            model="gpt-4o-mini", max_retries=3, max_output_tokens=5, budget=budget
        )
        with pytest.raises(BudgetExceededError, match="cumulative"):
            await client.complete(system="s", user="u")
        assert len(completion.calls) == 2
        assert budget.consumed_tokens == 14

    async def test_does_not_retry_on_programmatic_error(
        self, completion: ScriptedCompletion
    ) -> None:
        """A non-string payload raises LLMError immediately without retrying."""
        completion.responses = [ScriptedCompletion.response(42)]
        client = LiteLLMClient(model="gpt-4o-mini", max_retries=5)
        with pytest.raises(LLMError, match="expected str content"):
            await client.complete(system="s", user="u")
        assert len(completion.calls) == 1

    async def test_does_not_retry_permanent_provider_error(
        self, completion: ScriptedCompletion
    ) -> None:
        completion.exceptions = [UnauthorizedError("bad key")]
        client = LiteLLMClient(model="gpt-4o-mini", max_retries=5)
        with pytest.raises(LLMError, match="non-retryable"):
            await client.complete(system="s", user="u")
        assert len(completion.calls) == 1

    async def test_uses_configured_timeout(self, completion: ScriptedCompletion) -> None:
        client = LiteLLMClient(model="gpt-4o-mini", timeout_seconds=12.5)
        await client.complete(system="s", user="u")
        assert completion.calls[0]["timeout"] == 12.5

    async def test_propagates_temperature(self, completion: ScriptedCompletion) -> None:
        client = LiteLLMClient(model="gpt-4o-mini")
        await client.complete(system="s", user="u", temperature=0.7)
        assert completion.calls[0]["temperature"] == 0.7

    async def test_total_timeout_includes_retry_backoff(
        self, completion: ScriptedCompletion
    ) -> None:
        """Retries cannot extend the configured total provider deadline."""
        completion.exceptions = [RuntimeError("transient provider failure") for _ in range(6)]
        client = LiteLLMClient(
            model="gpt-4o-mini",
            timeout_seconds=0.02,
            max_retries=5,
            retry_backoff_seconds=1.0,
        )
        with pytest.raises(LLMError, match="exceeded its total timeout"):
            await client.complete(system="s", user="u")
        assert len(completion.calls) == 1

    async def test_enforces_timeout_at_client_boundary(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A provider that ignores its timeout cannot hold the request forever."""
        self.install(monkeypatch, BlockingCompletion())
        client = LiteLLMClient(model="gpt-4o-mini", timeout_seconds=0.01, max_retries=0)
        with pytest.raises(LLMError, match="exceeded its total timeout"):
            await client.complete(system="s", user="u")

    async def test_provider_hang_counts_as_a_breaker_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A provider that never answers opens the circuit like any other failure."""
        self.install(monkeypatch, BlockingCompletion())
        breaker = InMemoryCircuitBreaker(failure_threshold=1, recovery_seconds=60.0)
        client = LiteLLMClient(
            model="gpt-4o-mini", timeout_seconds=0.01, max_retries=0, circuit_breaker=breaker
        )
        with pytest.raises(LLMError, match="exceeded its total timeout"):
            await client.complete(system="s", user="u")
        assert breaker.failure_count == 1
        with pytest.raises(CircuitOpenError):
            await client.complete(system="s", user="u")

    async def test_propagates_cancellation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Request cancellation must stop an in-flight provider call immediately."""
        blocking = BlockingCompletion()
        self.install(monkeypatch, blocking)
        breaker = RecordingBreaker()
        client = LiteLLMClient(
            model="gpt-4o-mini", timeout_seconds=60.0, max_retries=0, circuit_breaker=breaker
        )
        task = asyncio.create_task(client.complete(system="s", user="u"))
        await blocking.started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert breaker.failures == 0, "a caller's cancellation is not a provider failure"

"""LLM client protocol, the litellm-backed client and ordered failover.

- `LLMClient`: the protocol any LLM backend satisfies.
- `LiteLLMClient`: the production implementation backed by `litellm`, with
  multi-provider routing, structured outputs via `json_schema`, a total
  request timeout, retries governed by `RetryPolicy`, a circuit breaker and
  an optional token budget.
- `FailoverLLMClient`: tries providers in priority order.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import litellm
import structlog
from opentelemetry import trace
from prometheus_client import Counter
from pydantic import BaseModel

from methodos.llm.breaker import CircuitBreaker, InMemoryCircuitBreaker
from methodos.llm.budget import TokenBudget
from methodos.llm.errors import BudgetExceededError, CircuitOpenError, LLMError
from methodos.llm.retry import RetryPolicy

__all__ = [
    "LLM_ATTEMPTS",
    "CompletionUsage",
    "FailoverLLMClient",
    "LLMClient",
    "LiteLLMClient",
]

logger = structlog.get_logger(__name__)
llm_tracer = trace.get_tracer("methodos.llm")
LLM_ATTEMPTS = Counter(
    "methodos_llm_attempts_total",
    "LLM provider attempts by model and outcome.",
    ["model", "outcome"],
)


@runtime_checkable
class LLMClient(Protocol):
    """Contract any LLM backend must satisfy."""

    async def complete(
        self,
        *,
        system: str,
        user: str,
        json_schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
        budget_scope: str | None = None,
    ) -> str:
        """Return the assistant text for `system` + `user`.

        Args:
            system: System prompt text.
            user: User prompt text.
            json_schema: Optional Pydantic model for structured output.
            temperature: Sampling temperature.
            budget_scope: Scope a scoped token budget charges.

        Returns:
            The assistant text.

        Raises:
            LLMError: If the backend cannot produce a completion.
        """
        ...

    async def close(self) -> None:
        """Release any resources the client owns, such as pools and breakers."""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class CompletionUsage:
    """Token usage a provider reported for one completion.

    Attributes:
        input_tokens: Prompt tokens, or `None` when the provider omitted usage.
        output_tokens: Completion tokens, or `None` when the provider omitted usage.
    """

    input_tokens: int | None
    output_tokens: int | None

    @classmethod
    def from_response(cls, response: Mapping[str, Any]) -> CompletionUsage:
        """Read the `usage` block of a litellm (OpenAI-shaped) response.

        Args:
            response: The completion response.

        Returns:
            The reported usage; missing counts are `None`.
        """
        usage = response.get("usage") or {}
        return cls(
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
        )

    def cost_usd(self, prices: Mapping[str, Any] | None) -> float | None:
        """Price the usage with a litellm model-cost entry.

        Args:
            prices: The model's entry in `litellm.model_cost`, if known.

        Returns:
            The cost in USD, or `None` when usage or prices are unknown.
        """
        if self.input_tokens is None or self.output_tokens is None or not prices:
            return None
        return self.input_tokens * float(
            prices.get("input_cost_per_token", 0.0)
        ) + self.output_tokens * float(prices.get("output_cost_per_token", 0.0))


@dataclass(frozen=True, slots=True, kw_only=True)
class BudgetCharge:
    """What one dispatched provider attempt charges to a token budget.

    Attributes:
        budget: The budget selected for the request's scope.
        system: System prompt text.
        user: User prompt text.
        output_tokens: Maximum tokens the provider may generate.
        scope: The request's budget scope, for logs.
    """

    budget: TokenBudget
    system: str
    user: str
    output_tokens: int
    scope: str | None

    async def reserve(self, model: str) -> None:
        """Reserve one attempt, counting and logging a rejection.

        Args:
            model: The model the attempt is for, for metrics and logs.

        Raises:
            BudgetExceededError: If the attempt would exceed a limit.
        """
        try:
            await self.budget.reserve_async(
                system=self.system, user=self.user, output_tokens=self.output_tokens
            )
        except BudgetExceededError:
            LLM_ATTEMPTS.labels(model, "budget_rejected").inc()
            logger.warning("llm_budget_rejected", model=model, budget_scope=self.scope)
            raise


class LiteLLMClient:
    """Multi-provider LLM client backed by litellm.

    The model identifier is anything litellm routes, e.g. `"gpt-4o-mini"`,
    `"anthropic/claude-sonnet-4-5"` or `"gemini/gemini-1.5-pro"`. Without an
    explicit API key litellm reads the provider's standard environment
    variable.
    """

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        api_base: str | None = None,
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
        retry_backoff_seconds: float = 0.25,
        max_retry_backoff_seconds: float = 8.0,
        max_output_tokens: int = 2048,
        circuit_breaker: CircuitBreaker | None = None,
        budget: TokenBudget | None = None,
    ) -> None:
        """Initialize the LiteLLM-backed client.

        Args:
            model: litellm model identifier.
            api_key: optional API key override.
            api_base: optional custom API base URL.
            timeout_seconds: total timeout for the complete request, including
                retries and backoff.
            max_retries: retries on transient failures; total attempts = max_retries + 1.
            retry_backoff_seconds: initial exponential delay between retries.
            max_retry_backoff_seconds: upper bound for exponential backoff.
            max_output_tokens: upper bound for generated response tokens.
            circuit_breaker: optional upstream failure breaker; a new local
                breaker is created when omitted.
            budget: optional shared token budget, suitable for tenant-scoped
                accounting when injected by the application. A
                :class:`ScopedTokenBudget` requires `budget_scope` on every
                request and is suitable for graph-scoped accounting. Every
                attempt the circuit breaker admits is reserved just before it
                is dispatched, because the provider may bill each one;
                requests the breaker sheds are never charged.

        Raises:
            ValueError: If the model is empty or a numeric setting is out of
                range.
        """
        if not model:
            raise ValueError("model must be a non-empty string")
        if timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}")
        self.retry_policy = RetryPolicy(
            max_retries=max_retries,
            backoff_seconds=retry_backoff_seconds,
            max_backoff_seconds=max_retry_backoff_seconds,
        )
        if max_output_tokens <= 0:
            raise ValueError(f"max_output_tokens must be positive, got {max_output_tokens}")
        self.model = model
        self.api_key = api_key
        self.api_base = api_base
        self.timeout = timeout_seconds
        self.max_output_tokens = max_output_tokens
        self.circuit_breaker: CircuitBreaker = circuit_breaker or InMemoryCircuitBreaker()
        self.budget = budget

    async def close(self) -> None:
        """Close the circuit breaker and budget store and the resources they own."""
        await self.circuit_breaker.close()
        if self.budget is not None:
            await self.budget.close()

    async def dispatch(
        self, kwargs: dict[str, Any], *, attempt: int, window: asyncio.Timeout
    ) -> Any:
        """Send one provider attempt, counting a hang cut off by the deadline.

        When the total timeout expires while the provider has not answered,
        the attempt is recorded as a circuit-breaker failure before the
        cancellation propagates, so a hanging provider opens the circuit. A
        caller's own cancellation is not a provider failure and is not
        recorded.

        Args:
            kwargs: Keyword arguments for `litellm.acompletion`.
            attempt: Zero-based attempt index.
            window: The request's total-timeout context.

        Returns:
            The provider response.

        Raises:
            asyncio.CancelledError: If the request is cancelled or its total
                timeout expires during the attempt.
        """
        try:
            with llm_tracer.start_as_current_span("methodos.llm.attempt") as span:
                span.set_attribute("methodos.llm.model", self.model)
                span.set_attribute("methodos.llm.attempt", attempt + 1)
                return await litellm.acompletion(**kwargs)
        except asyncio.CancelledError:
            if window.expired():
                LLM_ATTEMPTS.labels(self.model, "failed").inc()
                logger.warning(
                    "llm_attempt_failed",
                    model=self.model,
                    attempt=attempt + 1,
                    total_attempts=self.retry_policy.total_attempts,
                    error_type="TimeoutError",
                    retryable=False,
                )
                await asyncio.shield(self.circuit_breaker.record_failure_async())
            raise

    async def complete_with_retries(
        self,
        kwargs: dict[str, Any],
        window: asyncio.Timeout,
        charge: BudgetCharge | None = None,
    ) -> str:
        """Execute provider attempts within the caller's total timeout.

        Args:
            kwargs: Keyword arguments for `litellm.acompletion`.
            window: The request's total-timeout context.
            charge: What each admitted attempt reserves, when budgeted.

        Returns:
            The assistant text.

        Raises:
            BudgetExceededError: If the budget rejects an admitted attempt.
            CircuitOpenError: If the circuit breaker sheds the attempt.
            LLMError: If a failure is permanent or every attempt failed.
        """
        last_exc: Exception | None = None
        total_attempts = self.retry_policy.total_attempts
        for attempt in range(total_attempts):
            if not await self.circuit_breaker.allow_request_async():
                LLM_ATTEMPTS.labels(self.model, "circuit_open").inc()
                logger.warning("llm_circuit_open", model=self.model, attempt=attempt + 1)
                raise CircuitOpenError(f"LLM provider circuit is open for model {self.model}")
            if charge is not None:
                await charge.reserve(self.model)
            LLM_ATTEMPTS.labels(self.model, "started").inc()
            logger.debug(
                "llm_attempt_started",
                model=self.model,
                attempt=attempt + 1,
                total_attempts=total_attempts,
            )
            try:
                response = await self.dispatch(kwargs, attempt=attempt, window=window)
                content = response["choices"][0]["message"]["content"]
                if not isinstance(content, str):
                    raise LLMError(
                        f"expected str content from {self.model}, got {type(content).__name__}"
                    )
            except LLMError:
                LLM_ATTEMPTS.labels(self.model, "failed").inc()
                raise
            except Exception as exc:
                LLM_ATTEMPTS.labels(self.model, "failed").inc()
                last_exc = exc
                if not self.retry_policy.is_retryable(exc):
                    logger.exception(
                        "llm_attempt_failed",
                        model=self.model,
                        attempt=attempt + 1,
                        total_attempts=total_attempts,
                        error_type=type(exc).__name__,
                        retryable=False,
                    )
                    raise LLMError(f"non-retryable LLM call failure for {self.model}") from exc
                logger.warning(
                    "llm_attempt_failed",
                    model=self.model,
                    attempt=attempt + 1,
                    total_attempts=total_attempts,
                    error_type=type(exc).__name__,
                    error=str(exc),
                    retryable=True,
                )
                await self.circuit_breaker.record_failure_async()
                if self.retry_policy.should_wait(attempt):
                    delay = self.retry_policy.delay(exc, attempt)
                    logger.info(
                        "llm_retry_scheduled",
                        model=self.model,
                        attempt=attempt + 1,
                        delay_seconds=delay,
                    )
                    await asyncio.sleep(delay)
            else:
                await self.circuit_breaker.record_success_async()
                LLM_ATTEMPTS.labels(self.model, "succeeded").inc()
                usage = CompletionUsage.from_response(response)
                logger.info(
                    "llm_attempt_succeeded",
                    model=self.model,
                    attempt=attempt + 1,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    cost_usd=usage.cost_usd(litellm.model_cost.get(self.model)),
                )
                return content
        assert last_exc is not None
        logger.error("llm_retries_exhausted", model=self.model, total_attempts=total_attempts)
        raise LLMError(
            f"LLM call to {self.model} failed after {total_attempts} attempts"
        ) from last_exc

    def budget_charge(
        self, *, system: str, user: str, budget_scope: str | None
    ) -> BudgetCharge | None:
        """Select the budget for `budget_scope` before any attempt is admitted.

        Args:
            system: System prompt text.
            user: User prompt text.
            budget_scope: The request's budget scope.

        Returns:
            What each attempt reserves, or `None` without a budget.

        Raises:
            BudgetExceededError: If the budget requires a scope the request
                lacks.
        """
        if self.budget is None:
            return None
        try:
            budget = self.budget.budget_for(budget_scope)
        except BudgetExceededError:
            LLM_ATTEMPTS.labels(self.model, "budget_rejected").inc()
            logger.warning("llm_budget_rejected", model=self.model, budget_scope=budget_scope)
            raise
        return BudgetCharge(
            budget=budget,
            system=system,
            user=user,
            output_tokens=self.max_output_tokens,
            scope=budget_scope,
        )

    async def complete(
        self,
        *,
        system: str,
        user: str,
        json_schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
        budget_scope: str | None = None,
    ) -> str:
        """Send a chat-completion request and return the assistant text.

        Retries up to `max_retries` times on transient failures (network
        errors, rate limits). After exhaustion, raises the last underlying
        exception as `LLMError`.

        When `json_schema` is provided, the response is requested with
        litellm's `response_format` set to a JSON Schema describing the
        target Pydantic model.

        Args:
            system: System prompt text.
            user: User prompt text.
            json_schema: Optional Pydantic model for structured output.
            temperature: Sampling temperature.
            budget_scope: Required scope when using a scoped token budget.

        Returns:
            Assistant text (or JSON string if `json_schema` is set).

        Raises:
            BudgetExceededError: If the token budget rejects the request or
                one of its attempts.
            LLMError: If the provider fails or the total timeout elapses.
        """
        charge = self.budget_charge(system=system, user=user, budget_scope=budget_scope)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "timeout": self.timeout,
            "max_tokens": self.max_output_tokens,
        }
        if self.api_key is not None:
            kwargs["api_key"] = self.api_key
        if self.api_base is not None:
            kwargs["api_base"] = self.api_base
        if json_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": json_schema.__name__,
                    "schema": json_schema.model_json_schema(),
                },
            }

        try:
            async with asyncio.timeout(self.timeout) as window:
                return await self.complete_with_retries(kwargs, window, charge)
        except TimeoutError as exc:
            LLM_ATTEMPTS.labels(self.model, "timeout").inc()
            logger.warning("llm_request_timed_out", model=self.model, timeout_seconds=self.timeout)
            raise LLMError(f"LLM call to {self.model} exceeded its total timeout") from exc


class FailoverLLMClient:
    """Ordered failover strategy over multiple :class:`LLMClient` providers.

    Each provider owns its retry and circuit-breaker policy. This wrapper only
    moves to the next provider after a provider reports an ``LLMError``. It
    deliberately does not catch ``asyncio.CancelledError`` or arbitrary
    exceptions, so request cancellation and programming errors remain visible
    to the caller.
    """

    def __init__(self, providers: Sequence[LLMClient]) -> None:
        """Initialize with at least one provider in priority order.

        Args:
            providers: Clients to try, highest priority first.

        Raises:
            ValueError: If `providers` is empty.
        """
        if not providers:
            raise ValueError("providers must contain at least one client")
        self.providers = tuple(providers)

    async def close(self) -> None:
        """Close every provider, even when an earlier one fails to close.

        Raises:
            ExceptionGroup: If any provider fails to close; each failure is
                included.
        """
        failures: list[Exception] = []
        for provider in self.providers:
            try:
                await provider.close()
            except Exception as exc:
                logger.exception("llm_provider_close_failed", provider_type=type(provider).__name__)
                failures.append(exc)
        if failures:
            raise ExceptionGroup("failed to close LLM providers", failures)

    async def complete(
        self,
        *,
        system: str,
        user: str,
        json_schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
        budget_scope: str | None = None,
    ) -> str:
        """Return the first successful response, failing only after all providers.

        Args:
            system: System prompt text.
            user: User prompt text.
            json_schema: Optional Pydantic model for structured output.
            temperature: Sampling temperature.
            budget_scope: Optional budget scope forwarded to each provider.

        Returns:
            The first provider's assistant text.

        Raises:
            LLMError: If every provider fails; each failure is attached as a note.
        """
        failures: list[LLMError] = []
        request_options: dict[str, Any] = {
            "system": system,
            "user": user,
            "json_schema": json_schema,
            "temperature": temperature,
        }
        if budget_scope is not None:
            request_options["budget_scope"] = budget_scope
        for index, provider in enumerate(self.providers):
            with llm_tracer.start_as_current_span("methodos.llm.failover") as span:
                span.set_attribute("methodos.llm.provider_index", index)
                span.set_attribute("methodos.llm.provider_type", type(provider).__name__)
                try:
                    return await provider.complete(**request_options)
                except LLMError as exc:
                    span.record_exception(exc)
                    failures.append(exc)
                    logger.warning(
                        "llm_provider_failed_over",
                        provider_index=index,
                        provider_count=len(self.providers),
                        provider_type=type(provider).__name__,
                        error=str(exc),
                    )
        error = LLMError(f"all {len(self.providers)} LLM providers failed")
        for failure in failures:
            error.add_note(str(failure))
        raise error from failures[-1]

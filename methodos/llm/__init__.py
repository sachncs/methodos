"""LLM client interface and a litellm-backed implementation.

This module defines:
- `LLMClient`: a `typing.Protocol` describing the contract any LLM backend
  must satisfy. Concrete implementations satisfy it via duck typing.
- `LiteLLMClient`: the default production implementation, backed by
  `litellm`. Supports multi-provider routing (OpenAI, Anthropic, Google,
  Grok, local models), structured outputs via `json_schema`, and retries
  with exponential backoff.

Engineering notes:
- All I/O is `async def`. litellm exposes `acompletion`.
- Public configuration attributes are documented; implementation-only state
  follows the one-leading-underscore convention.
- No lazy imports: `litellm` is a hard dependency at the top of the file.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import litellm
from opentelemetry import trace
from prometheus_client import Counter
from pydantic import BaseModel

from methodos.llm.breaker import (
    AsyncCircuitBreaker,
    CircuitBreaker,
    PostgresCircuitBreaker,
    SQLiteCircuitBreaker,
)
from methodos.llm.budget import (
    InMemoryTokenBudget,
    PostgresTokenBudget,
    ScopedTokenBudget,
    SQLiteTokenBudget,
    TokenBudget,
    TokenLimits,
    TokenPricing,
)
from methodos.llm.errors import BudgetExceededError, CircuitOpenError, LLMError
from methodos.llm.retry import RetryPolicy

logger = logging.getLogger(__name__)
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
        """Return the assistant text for `system` + `user`."""
        ...


class LiteLLMClient:
    """Multi-provider LLM client backed by litellm.

    Args:
        model: model identifier understood by litellm (e.g. `"gpt-4o-mini"`,
            `"anthropic/claude-sonnet-4-5"`, `"gemini/gemini-1.5-pro"`).
        api_key: optional API key override; otherwise read from the
            provider's standard environment variable by litellm.
        api_base: optional custom API base URL.
        timeout_seconds: total timeout for the complete request, including
            retries and backoff.
        max_retries: number of retries on transient failures (total
            attempts = `max_retries + 1`).
        retry_backoff_seconds: initial exponential delay between retries.
        max_retry_backoff_seconds: upper bound for exponential backoff.
        max_output_tokens: upper bound for generated response tokens.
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
        circuit_breaker: AsyncCircuitBreaker | None = None,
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
                request and is suitable for graph-scoped accounting.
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
        self.circuit_breaker: AsyncCircuitBreaker = circuit_breaker or CircuitBreaker()
        self.budget = budget

    async def close(self) -> None:
        """Close an injected budget store when it owns async resources."""
        if self.budget is not None:
            await self.budget.close()

    async def _complete_with_retries(self, kwargs: dict[str, Any]) -> str:
        """Execute provider attempts within the caller's total timeout."""
        last_exc: Exception | None = None
        total_attempts = self.retry_policy.total_attempts
        for attempt in range(total_attempts):
            if not await self.circuit_breaker.allow_request_async():
                LLM_ATTEMPTS.labels(self.model, "circuit_open").inc()
                raise CircuitOpenError(f"LLM provider circuit is open for model {self.model}")
            LLM_ATTEMPTS.labels(self.model, "started").inc()
            try:
                with llm_tracer.start_as_current_span("methodos.llm.attempt") as span:
                    span.set_attribute("methodos.llm.model", self.model)
                    span.set_attribute("methodos.llm.attempt", attempt + 1)
                    try:
                        response = await litellm.acompletion(**kwargs)
                    except Exception as exc:
                        span.record_exception(exc)
                        raise
                content = response["choices"][0]["message"]["content"]
                if not isinstance(content, str):
                    raise LLMError(
                        f"expected str content from {self.model}, got {type(content).__name__}"
                    )
                await self.circuit_breaker.record_success_async()
                LLM_ATTEMPTS.labels(self.model, "succeeded").inc()
                return content
            except LLMError:
                LLM_ATTEMPTS.labels(self.model, "failed").inc()
                raise
            except Exception as exc:
                LLM_ATTEMPTS.labels(self.model, "failed").inc()
                last_exc = exc
                logger.warning(
                    "litellm attempt %d/%d for model %s failed: %s",
                    attempt + 1,
                    total_attempts,
                    self.model,
                    exc,
                )
                if not self.retry_policy.is_retryable(exc):
                    raise LLMError(f"non-retryable LLM call failure for {self.model}") from exc
                await self.circuit_breaker.record_failure_async()
                if self.retry_policy.should_wait(attempt):
                    await asyncio.sleep(self.retry_policy.delay(exc, attempt))
        assert last_exc is not None
        logger.error(
            "litellm exhausted %d attempts for model %s",
            total_attempts,
            self.model,
        )
        raise LLMError(
            f"LLM call to {self.model} failed after {total_attempts} attempts"
        ) from last_exc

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
        """
        if self.budget is not None:
            try:
                await self.budget.budget_for(budget_scope).reserve_async(
                    system=system,
                    user=user,
                    output_tokens=self.max_output_tokens,
                )
            except BudgetExceededError:
                LLM_ATTEMPTS.labels(self.model, "budget_rejected").inc()
                raise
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
            async with asyncio.timeout(self.timeout):
                return await self._complete_with_retries(kwargs)
        except TimeoutError as exc:
            LLM_ATTEMPTS.labels(self.model, "timeout").inc()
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
        """Initialize with at least one provider in priority order."""
        if not providers:
            raise ValueError("providers must contain at least one client")
        self.providers = tuple(providers)

    async def complete(
        self,
        *,
        system: str,
        user: str,
        json_schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
        budget_scope: str | None = None,
    ) -> str:
        """Return the first successful response, failing only after all providers."""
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
                        "LLM provider %d/%d failed; trying the next provider",
                        index + 1,
                        len(self.providers),
                    )
        error = LLMError(f"all {len(self.providers)} LLM providers failed")
        for failure in failures:
            error.add_note(str(failure))
        raise error from failures[-1]


__all__ = [
    "LLM_ATTEMPTS",
    "AsyncCircuitBreaker",
    "BudgetExceededError",
    "CircuitBreaker",
    "CircuitOpenError",
    "FailoverLLMClient",
    "InMemoryTokenBudget",
    "LLMClient",
    "LLMError",
    "LiteLLMClient",
    "PostgresCircuitBreaker",
    "PostgresTokenBudget",
    "RetryPolicy",
    "SQLiteCircuitBreaker",
    "SQLiteTokenBudget",
    "ScopedTokenBudget",
    "TokenBudget",
    "TokenLimits",
    "TokenPricing",
]

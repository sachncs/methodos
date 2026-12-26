"""Errors raised by LLM clients, budgets and circuit breakers."""

from __future__ import annotations

import structlog

__all__ = [
    "BudgetExceededError",
    "CircuitOpenError",
    "LLMError",
]

logger = structlog.get_logger(__name__)


class LLMError(RuntimeError):
    """Raised when an LLM backend fails after exhausting retries."""


class CircuitOpenError(LLMError):
    """Raised while a provider circuit is open and calls are being shed."""


class BudgetExceededError(LLMError):
    """Raised before a request would exceed its configured token budget."""

    @classmethod
    def detected(cls, message: str, *, limit: str, **context: object) -> BudgetExceededError:
        """Log a rejected reservation and return the error to raise.

        Args:
            message: Human-readable description of the exceeded limit.
            limit: Which limit was hit, for example `total_tokens` or `cost_usd`.
            **context: Key-value context such as the backend and budget key.

        Returns:
            The error describing the rejection.
        """
        logger.warning("token_budget_exceeded", limit=limit, **context)
        return cls(message)

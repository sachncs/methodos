"""Errors raised by LLM clients, budgets and circuit breakers."""

from __future__ import annotations

__all__ = [
    "BudgetExceededError",
    "CircuitOpenError",
    "LLMError",
]


class LLMError(RuntimeError):
    """Raised when an LLM backend fails after exhausting retries."""


class CircuitOpenError(LLMError):
    """Raised while a provider circuit is open and calls are being shed."""


class BudgetExceededError(LLMError):
    """Raised before a request would exceed its configured token budget."""

"""Retry policy for LLM provider calls."""

from __future__ import annotations

import email.utils
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, cast

import litellm

__all__ = [
    "RetryPolicy",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class RetryPolicy:
    """Classify provider failures and compute bounded retry delays.

    Attributes:
        max_retries: Retries on transient failures; total attempts are
            ``max_retries + 1``.
        backoff_seconds: Initial exponential delay between retries.
        max_backoff_seconds: Upper bound for every retry delay, including
            provider ``Retry-After`` hints.
    """

    RETRYABLE_ERRORS: ClassVar[tuple[type[BaseException], ...]] = tuple(
        cast(type[BaseException], getattr(litellm, name))
        for name in (
            "APIConnectionError",
            "BadGatewayError",
            "InternalServerError",
            "RateLimitError",
            "RouterRateLimitError",
            "ServiceUnavailableError",
        )
    )
    PERMANENT_ERRORS: ClassVar[tuple[type[BaseException], ...]] = tuple(
        cast(type[BaseException], getattr(litellm, name))
        for name in (
            "AuthenticationError",
            "BadRequestError",
            "ContentPolicyViolationError",
            "ContextWindowExceededError",
            "InvalidRequestError",
            "NotFoundError",
            "PermissionDeniedError",
            "UnsupportedParamsError",
            "UnprocessableEntityError",
        )
    )
    PERMANENT_NAME_MARKERS: ClassVar[tuple[str, ...]] = (
        "authentication",
        "authorization",
        "badrequest",
        "invalidrequest",
    )

    max_retries: int = 3
    backoff_seconds: float = 0.25
    max_backoff_seconds: float = 8.0

    def __post_init__(self) -> None:
        """Validate retry counts and backoff bounds.

        Raises:
            ValueError: If a count or delay is negative, or the maximum delay
                is smaller than the initial delay.
        """
        if self.max_retries < 0:
            raise ValueError(f"max_retries must be non-negative, got {self.max_retries}")
        if self.backoff_seconds < 0:
            raise ValueError(
                f"retry_backoff_seconds must be non-negative, got {self.backoff_seconds}"
            )
        if self.max_backoff_seconds < self.backoff_seconds:
            raise ValueError("max_retry_backoff_seconds must be >= retry_backoff_seconds")

    @property
    def total_attempts(self) -> int:
        """Return the number of provider attempts, including the first one."""
        return self.max_retries + 1

    def is_retryable(self, exc: Exception) -> bool:
        """Return whether a provider failure is safe to retry.

        Args:
            exc: The exception raised by the provider call.

        Returns:
            True for transient failures such as rate limits, server errors and
            connection problems; False for permanent request failures.
        """
        if isinstance(exc, self.PERMANENT_ERRORS):
            return False
        if isinstance(exc, self.RETRYABLE_ERRORS):
            return True
        status_code = getattr(exc, "status_code", None)
        if isinstance(status_code, int):
            if status_code == 429 or status_code >= 500:
                return True
            if 400 <= status_code < 500:
                return False
        error_name = type(exc).__name__.lower()
        if any(marker in error_name for marker in self.PERMANENT_NAME_MARKERS):
            return False
        return isinstance(exc, (ConnectionError, OSError, TimeoutError, RuntimeError))

    @staticmethod
    def retry_after_seconds(exc: Exception) -> float | None:
        """Read an upstream numeric or HTTP-date retry hint from an exception.

        Args:
            exc: The provider exception, possibly carrying ``headers`` or a
                ``response`` with headers.

        Returns:
            The non-negative number of seconds to wait, or None when the hint
            is absent or malformed.
        """
        headers = getattr(exc, "headers", None)
        if not isinstance(headers, Mapping):
            response = getattr(exc, "response", None)
            headers = getattr(response, "headers", None)
        if not isinstance(headers, Mapping):
            return None
        raw_value: object = next(
            (value for key, value in headers.items() if str(key).lower() == "retry-after"),
            None,
        )
        if not isinstance(raw_value, (str, int, float)):
            return None
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            try:
                retry_at = email.utils.parsedate_to_datetime(str(raw_value))
                value = retry_at.timestamp() - time.time()
            except (TypeError, ValueError, OverflowError):
                return None
        return value if math.isfinite(value) and value >= 0 else None

    def should_wait(self, attempt: int) -> bool:
        """Return whether to sleep after the zero-based failed `attempt`.

        Args:
            attempt: Zero-based index of the attempt that just failed.

        Returns:
            True when another attempt follows and backoff is enabled.
        """
        return attempt < self.total_attempts - 1 and self.backoff_seconds > 0

    def delay(self, exc: Exception, attempt: int) -> float:
        """Return a bounded backoff, honoring a provider retry hint.

        Args:
            exc: The provider exception that caused the retry.
            attempt: Zero-based index of the attempt that just failed.

        Returns:
            The delay in seconds before the next attempt.
        """
        exponential: float = min(
            float(self.max_backoff_seconds),
            float(self.backoff_seconds) * (2**attempt),
        )
        retry_after = self.retry_after_seconds(exc)
        if retry_after is None:
            return exponential
        return min(float(self.max_backoff_seconds), max(exponential, retry_after))

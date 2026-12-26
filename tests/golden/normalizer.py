"""Normalization of volatile values before snapshot comparison."""

from __future__ import annotations

import re
from typing import Any


class GoldenNormalizer:
    """Replaces run-specific values (ids, timestamps, temp paths) with tokens."""

    UUID_PATTERN = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b")
    HEX_PATTERN = re.compile(r"\b[0-9a-f]{32,64}\b")
    TIMESTAMP_PATTERN = re.compile(
        r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?(\+00:00|Z)?\b"
    )
    EPOCH_KEYS = frozenset(
        {
            "created_at",
            "updated_at",
            "timestamp",
            "lease_expires_at",
            "started_at",
            "finished_at",
            "last_heartbeat",
        }
    )

    def __init__(self, *, temp_root: str | None = None) -> None:
        """Initialize the normalizer.

        Args:
            temp_root: Temporary directory path to replace with `<tmp>`.
        """
        self.temp_root = temp_root

    def text(self, value: str) -> str:
        """Normalize one string value."""
        if self.temp_root:
            value = value.replace(self.temp_root, "<tmp>")
        value = self.UUID_PATTERN.sub("<uuid>", value)
        value = self.TIMESTAMP_PATTERN.sub("<timestamp>", value)
        return self.HEX_PATTERN.sub("<hex>", value)

    def value(self, data: Any, key: str | None = None) -> Any:
        """Recursively normalize a JSON-like value."""
        if key in self.EPOCH_KEYS and data is not None:
            return "<time>"
        if isinstance(data, dict):
            return {name: self.value(item, name) for name, item in sorted(data.items())}
        if isinstance(data, list | tuple):
            return [self.value(item) for item in data]
        if isinstance(data, str):
            return self.text(data)
        return data

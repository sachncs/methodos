"""Rejection memory of Algorithm 1 (paper §3.3, step 4)."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence

import structlog

from methodos.domain.edits import Edit

logger = structlog.get_logger(__name__)


class RejectionMemory:
    """Bounded FIFO of rejected candidates shown to the refiner.

    Each rejection is remembered by its first edit and the validation score
    it was rejected at; the oldest entry is dropped when full.

    Attributes:
        max_size: Capacity.
        store: `(edit, score)` entries, oldest first.
    """

    def __init__(self, max_size: int = 32) -> None:
        """Initialize the rejection FIFO.

        Args:
            max_size: Capacity; must be positive.

        Raises:
            ValueError: If `max_size` is not positive.
        """
        if max_size <= 0:
            raise ValueError(f"max_size must be positive, got {max_size}")
        self.max_size = max_size
        self.store: deque[tuple[Edit, float]] = deque(maxlen=max_size)

    def __len__(self) -> int:
        """Return the number of stored rejections."""
        return len(self.store)

    def add(self, edits: Sequence[Edit], val_score: float) -> None:
        """Record the first rejected edit as a marker for this rejection.

        Args:
            edits: The rejected candidate's edits; nothing is stored if empty.
            val_score: Validation score the candidate was rejected at.
        """
        if not edits:
            return
        self.store.append((edits[0], val_score))
        logger.debug(
            "rejection_recorded", kind=edits[0].kind, val_score=val_score, size=len(self.store)
        )

    def snapshot(self) -> list[tuple[Edit, float]]:
        """Return a copy of the stored `(edit, score)` entries, oldest first."""
        return list(self.store)


__all__ = ["RejectionMemory"]

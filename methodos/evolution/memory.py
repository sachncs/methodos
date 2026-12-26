"""Rejection memory `H_rejected` of Algorithm 1 (paper §3.3, step 4)."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass

import structlog

from methodos.domain.edits import Edit

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class Rejection:
    """One rejected candidate (Algorithm 1, lines 12 and 19).

    A candidate is rejected either structurally, before any validation
    rollout, with `diagnostics` explaining why, or by the acceptance gate
    with the validation score it reached.

    Attributes:
        edits: Every edit of the rejected proposal, in order.
        val_score: Validation score of the candidate; `None` when it was
            rejected structurally and never evaluated.
        diagnostics: Structural-failure diagnostics `d_k`; empty for a gate
            rejection.
    """

    edits: tuple[Edit, ...]
    val_score: float | None = None
    diagnostics: tuple[str, ...] = ()

    def render(self) -> str:
        """Serialize the rejection for the refiner prompt (`SerializeRejections`).

        Returns:
            One line giving the reason followed by the edits as a JSON array.
        """
        if self.val_score is None:
            reason = "structural: " + "; ".join(self.diagnostics)
        else:
            reason = f"val_score={self.val_score:.3f}"
        edits = json.dumps([edit.model_dump(mode="json") for edit in self.edits])
        return f"REJECTED ({reason}): {edits}"


class RejectionMemory:
    """Bounded FIFO of rejected candidates shown to the refiner.

    The oldest rejection is dropped when the memory is full.

    Attributes:
        max_size: Capacity.
        store: Rejections, oldest first.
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
        self.store: deque[Rejection] = deque(maxlen=max_size)

    def __len__(self) -> int:
        """Return the number of stored rejections."""
        return len(self.store)

    def add(self, rejection: Rejection) -> None:
        """Record a rejected candidate.

        Args:
            rejection: The rejection; nothing is stored when it has no edits,
                because an empty proposal carries no evidence for the refiner.
        """
        if not rejection.edits:
            logger.debug("rejection_skipped_empty", val_score=rejection.val_score)
            return
        if len(self.store) == self.max_size:
            logger.debug("rejection_evicted", max_size=self.max_size)
        self.store.append(rejection)
        logger.debug(
            "rejection_recorded",
            edit_count=len(rejection.edits),
            val_score=rejection.val_score,
            diagnostics=list(rejection.diagnostics),
            size=len(self.store),
        )

    def snapshot(self) -> list[Rejection]:
        """Return a copy of the stored rejections, oldest first."""
        return list(self.store)


__all__ = ["Rejection", "RejectionMemory"]

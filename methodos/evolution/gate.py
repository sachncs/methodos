"""Candidate acceptance for Algorithm 1: structural check and score gate."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import structlog

from methodos.domain.analysis import GraphAnalyzer
from methodos.domain.edits import Edit, GraphEditor
from methodos.domain.schema import ProceduralGraph
from methodos.evolution.rollout import RolloutBatch

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class StructuralCheck:
    """Builds a candidate graph and rejects it if it is structurally unsound.

    Attributes:
        allow_cycles: Accept candidates with directed cycles.
    """

    allow_cycles: bool = False

    def candidate(self, graph: ProceduralGraph, edits: Sequence[Edit]) -> ProceduralGraph | None:
        """Apply `edits` to a copy of `graph` and validate the result.

        Args:
            graph: Current graph; it is not mutated.
            edits: Proposed edits.

        Returns:
            The candidate graph, or `None` if an edit does not apply or the
            result fails `GraphAnalyzer.validate`.
        """
        try:
            candidate = GraphEditor.apply(graph, edits)
        except ValueError as exc:
            logger.info("candidate_edit_rejected", graph_id=graph.id, reason=str(exc))
            return None
        issues = GraphAnalyzer(candidate).validate(allow_cycles=self.allow_cycles)
        if issues:
            logger.info(
                "candidate_structure_rejected",
                graph_id=graph.id,
                codes=sorted({issue.code for issue in issues}),
            )
            return None
        return candidate


@runtime_checkable
class AcceptanceGate(Protocol):
    """Decides whether a candidate graph replaces the incumbent."""

    def accepts(self, *, candidate: RolloutBatch, incumbent: RolloutBatch) -> bool:
        """Return whether the candidate's validation results warrant acceptance.

        Args:
            candidate: Validation rollouts of the candidate graph.
            incumbent: Validation rollouts of the current graph.

        Returns:
            `True` to accept the candidate.
        """
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class MeanScoreGate:
    """The paper's rule (Eq. 5): accept iff `S_cand >= S_prev` on mean score."""

    def accepts(self, *, candidate: RolloutBatch, incumbent: RolloutBatch) -> bool:
        """Return whether the candidate's mean score did not regress.

        Args:
            candidate: Validation rollouts of the candidate graph.
            incumbent: Validation rollouts of the current graph.

        Returns:
            `True` when the candidate's mean is at least the incumbent's.
        """
        return candidate.mean_score >= incumbent.mean_score


__all__ = ["AcceptanceGate", "MeanScoreGate", "StructuralCheck"]

"""Candidate acceptance for Algorithm 1: structural check and score gate."""

from __future__ import annotations

import math
import random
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
class PreparedCandidate:
    """Result of `StructuralCheck.prepare`: `(G_cand, d_k)` in Algorithm 1.

    Attributes:
        graph: The candidate graph, or `None` when it failed the checks.
        diagnostics: Why the candidate failed; empty on success.
    """

    graph: ProceduralGraph | None
    diagnostics: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class StructuralCheck:
    """Builds a candidate graph and diagnoses structural failures (`PrepareCandidate`).

    When cycles are disallowed, cycle-closing edges are removed before
    validation instead of rejecting the candidate (paper App. B.6); when
    cycles are allowed, both the repair and the acyclicity check are skipped.

    Attributes:
        allow_cycles: Accept candidates with directed cycles.
    """

    allow_cycles: bool = False

    def prepare(self, graph: ProceduralGraph, edits: Sequence[Edit]) -> PreparedCandidate:
        """Apply `edits` to a copy of `graph` and validate the result.

        Args:
            graph: Current graph; it is not mutated.
            edits: Proposed edits.

        Returns:
            The candidate, cycle-repaired unless cycles are allowed, or
            diagnostics when an edit does not apply or the result fails
            `GraphAnalyzer.validate`.
        """
        try:
            candidate = GraphEditor.apply(graph, edits)
        except ValueError as exc:
            logger.info("candidate_edit_rejected", graph_id=graph.id, reason=str(exc))
            return PreparedCandidate(graph=None, diagnostics=(f"edit_failed: {exc}",))
        if not self.allow_cycles:
            candidate = GraphAnalyzer(candidate).repair_cycles().graph
        logger.debug("candidate_prepared", graph_id=graph.id, edit_count=len(edits))
        issues = GraphAnalyzer(candidate).validate(allow_cycles=self.allow_cycles)
        if issues:
            logger.info(
                "candidate_structure_rejected",
                graph_id=graph.id,
                codes=sorted({issue.code for issue in issues}),
            )
            return PreparedCandidate(
                graph=None,
                diagnostics=tuple(f"{issue.code}: {issue.message}" for issue in issues),
            )
        return PreparedCandidate(graph=candidate)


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
        accepted = candidate.mean_score >= incumbent.mean_score
        logger.debug(
            "mean_score_gate_decided",
            candidate_score=candidate.mean_score,
            incumbent_score=incumbent.mean_score,
            accepted=accepted,
        )
        return accepted


@dataclass(frozen=True, slots=True, kw_only=True)
class PairedBootstrapGate:
    """Opt-in gate: accept only a statistically supported improvement.

    The candidate and the incumbent must be scored on the same validation
    tasks in the same order. The gate bootstraps the mean of the per-task
    differences `candidate - incumbent` and accepts when the lower bound of
    the two-sided `confidence` interval exceeds `min_improvement`. Unlike the
    paper's `MeanScoreGate`, a candidate that only ties or wins by noise is
    rejected, so no-op edits are rarely accepted.

    Attributes:
        resamples: Number of bootstrap resamples.
        confidence: Two-sided confidence level of the interval, in `(0, 1)`.
        min_improvement: Margin the lower bound must strictly exceed.
        seed: Seed of the resampling generator; equal inputs give equal
            decisions.
    """

    resamples: int = 2000
    confidence: float = 0.95
    min_improvement: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        """Reject unusable parameters.

        Raises:
            ValueError: If `resamples` is not positive or `confidence` is not
                strictly between 0 and 1.
        """
        if self.resamples <= 0:
            raise ValueError(f"resamples must be positive, got {self.resamples}")
        if not 0.0 < self.confidence < 1.0:
            raise ValueError(f"confidence must be in (0, 1), got {self.confidence}")

    @staticmethod
    def differences(*, candidate: RolloutBatch, incumbent: RolloutBatch) -> list[float]:
        """Return the per-task score differences `candidate - incumbent`.

        Args:
            candidate: Validation rollouts of the candidate graph.
            incumbent: Validation rollouts of the current graph.

        Returns:
            One difference per validation task, in task order.

        Raises:
            ValueError: If the batches were not run on the same tasks.
        """
        candidate_tasks = [trajectory.task for trajectory in candidate.trajectories]
        incumbent_tasks = [trajectory.task for trajectory in incumbent.trajectories]
        if candidate_tasks != incumbent_tasks:
            raise ValueError("paired gate needs both batches scored on the same tasks")
        return [cand - prev for cand, prev in zip(candidate.scores, incumbent.scores, strict=True)]

    def lower_bound(self, differences: Sequence[float]) -> float:
        """Return the bootstrap lower confidence bound of the mean difference.

        Args:
            differences: Per-task paired differences; must not be empty.

        Returns:
            The `(1 - confidence) / 2` quantile of the resampled means.
        """
        rng = random.Random(self.seed)
        count = len(differences)
        means = sorted(
            sum(rng.choices(differences, k=count)) / count for _ in range(self.resamples)
        )
        index = math.floor((1.0 - self.confidence) / 2.0 * self.resamples)
        return means[index]

    def accepts(self, *, candidate: RolloutBatch, incumbent: RolloutBatch) -> bool:
        """Return whether the paired improvement is significant.

        Args:
            candidate: Validation rollouts of the candidate graph.
            incumbent: Validation rollouts of the current graph, on the same
                tasks.

        Returns:
            `True` when the lower confidence bound exceeds
            `min_improvement`; `False` for empty batches.

        Raises:
            ValueError: If the batches were not run on the same tasks.
        """
        differences = self.differences(candidate=candidate, incumbent=incumbent)
        if not differences:
            logger.debug("paired_bootstrap_gate_decided", accepted=False, task_count=0)
            return False
        bound = self.lower_bound(differences)
        accepted = bound > self.min_improvement
        logger.debug(
            "paired_bootstrap_gate_decided",
            task_count=len(differences),
            lower_bound=bound,
            min_improvement=self.min_improvement,
            accepted=accepted,
        )
        return accepted


__all__ = [
    "AcceptanceGate",
    "MeanScoreGate",
    "PairedBootstrapGate",
    "PreparedCandidate",
    "StructuralCheck",
]

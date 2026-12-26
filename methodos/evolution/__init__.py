"""Self-evolving procedural graph: paper §3.3 Algorithm 1.

This module implements the offline self-evolution loop:

  For k in 1..K:
    1. Diagnostic rollout: run the adapter+solver on train tasks; record
       trajectories + scores.
    2. Refiner: ask an LLM to propose Edit operations on the graph based
       on success vs failure patterns.
    3. Validate candidate: apply edits structurally; check reachability,
       cycles, etc.
    4. Accept iff validation score did not regress; otherwise record the
       candidate in rejection memory.

Engineering:
- Pure functions for each step; `EvolutionEngine` orchestrates them.
- Public engine configuration is documented; implementation-only state follows
  the one-leading-underscore convention.
- No lazy imports: `PGAdapter` is imported at module level (no cycle).
"""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Sequence

from methodos.adapter import Solver
from methodos.domain.analysis import GraphAnalyzer
from methodos.domain.edits import Edit, GraphEditor
from methodos.domain.schema import ProceduralGraph
from methodos.evolution.refiner import Refiner
from methodos.evolution.rollout import ActionExecutor, NullActionExecutor, RolloutRunner
from methodos.llm import LLMClient
from methodos.storage import (
    EvolutionAuditRepository,
    EvolutionEvent,
    Repository,
    Task,
    Trajectory,
    VersionedRepository,
)

logger = logging.getLogger(__name__)


def validate_candidate(
    graph: ProceduralGraph, edits: Sequence[Edit], *, allow_cycles: bool = False
) -> ProceduralGraph | None:
    """Apply edits to a copy; return the candidate if structurally valid."""
    try:
        candidate = GraphEditor.apply(graph, list(edits))
    except ValueError as exc:
        logger.info("structural rejection: %s", exc)
        return None

    issues = GraphAnalyzer(candidate).validate(allow_cycles=allow_cycles)
    if issues:
        codes = sorted({i.code for i in issues})
        logger.info("candidate rejected by structural checks: %s", codes)
        return None
    return candidate


# ----------------------------------------------------------------------------
# RejectionMemory + EvolutionEngine
# ----------------------------------------------------------------------------


class RejectionMemory:
    """Bounded FIFO of rejected candidates (paper §3.3 step 4)."""

    def __init__(self, max_size: int = 32) -> None:
        """Initialize the rejection FIFO.

        Args:
            max_size: Capacity; must be positive.
        """
        if max_size <= 0:
            raise ValueError(f"max_size must be positive, got {max_size}")
        self.max_size = max_size
        self.store: deque[tuple[Edit, float]] = deque(maxlen=max_size)

    def __len__(self) -> int:
        """Return the number of stored rejections."""
        return len(self.store)

    def add(self, edits: Sequence[Edit], val_score: float) -> None:
        """Record the first rejected edit as a marker for this rejection."""
        if not edits:
            return
        self.store.append((edits[0], val_score))

    def snapshot(self) -> list[tuple[Edit, float]]:
        """Return a copy of stored rejections as a list of `(edit, score)`."""
        return list(self.store)


class EvolutionEngine:
    """Algorithm 1: greedy self-evolution with rejection memory."""

    def __init__(
        self,
        *,
        llm: LLMClient,
        repo: Repository,
        train_tasks: Sequence[Task],
        val_tasks: Sequence[Task],
        solver: Solver,
        k_rounds: int = 10,
        l_max_tokens: int = 8000,
        rejection_memory_size: int = 32,
        allow_cycles: bool = False,
        max_steps: int = 50,
        action_executor: ActionExecutor | None = None,
    ) -> None:
        """Initialize the evolution engine.

        Args:
            llm: LLM backend for refiner and solver prompts.
            repo: Persistence port for graphs and trajectories.
            train_tasks: Tasks used to collect diagnostic traces.
            val_tasks: Tasks used to score candidate graphs.
            solver: Host agent decision function.
            k_rounds: Maximum evolution rounds.
            l_max_tokens: Refiner context budget.
            rejection_memory_size: Capacity of rejection FIFO.
            allow_cycles: Permit cycles in candidate graphs.
            max_steps: Per-rollout step cap.
            action_executor: Host environment strategy for executing actions.
        """
        if k_rounds <= 0:
            raise ValueError(f"k_rounds must be positive, got {k_rounds}")
        if l_max_tokens <= 0:
            raise ValueError(f"l_max_tokens must be positive, got {l_max_tokens}")
        if max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {max_steps}")
        self.llm = llm
        self.repo = repo
        self.train: list[Task] = list(train_tasks)
        self.val: list[Task] = list(val_tasks)
        self.solver = solver
        self.rounds = k_rounds
        self.context_tokens = l_max_tokens
        self.allow_cycles = allow_cycles
        self.max_steps = max_steps
        self.runner = RolloutRunner(
            solver=solver,
            llm=llm,
            max_steps=max_steps,
            action_executor=action_executor or NullActionExecutor(),
        )
        self.refiner = Refiner(llm=llm, context_tokens=l_max_tokens)
        self.rejection = RejectionMemory(max_size=rejection_memory_size)

    async def run(self, graph: ProceduralGraph) -> ProceduralGraph:
        """Run K rounds of evolution; return the retained graph.

        Args:
            graph: Starting graph.

        Returns:
            The graph retained at the end of evolution (last accepted or
            the starting graph if nothing improved).
        """
        current = graph
        current_score = await self.score_validation(current)
        logger.info("initial validation score: %.3f", current_score)

        for round_idx in range(1, self.rounds + 1):
            previous_score = current_score
            traces = await self.collect_diagnostic_traces(current)
            edits = await self.refiner.propose(
                graph=current,
                traces=traces,
                rejected=self.rejection.snapshot(),
            )
            candidate = validate_candidate(
                current,
                edits,
                allow_cycles=self.allow_cycles,
            )
            if candidate is None:
                self.rejection.add(edits, current_score)
                await self._record_event(
                    graph.id,
                    round_idx,
                    "rejected_structural",
                    previous_score,
                    None,
                    len(edits),
                )
                logger.info("round %d: rejected (structural)", round_idx)
                continue

            candidate_score = await self.score_validation(candidate)
            if candidate_score >= current_score:
                current = candidate
                current_score = candidate_score
                await self._record_event(
                    graph.id,
                    round_idx,
                    "accepted",
                    previous_score,
                    candidate_score,
                    len(edits),
                )
                logger.info(
                    "round %d: accepted (val_score=%.3f)",
                    round_idx,
                    candidate_score,
                )
            else:
                self.rejection.add(edits, candidate_score)
                await self._record_event(
                    graph.id,
                    round_idx,
                    "rejected_score",
                    previous_score,
                    candidate_score,
                    len(edits),
                )
                logger.info(
                    "round %d: rejected (val_score=%.3f < %.3f)",
                    round_idx,
                    candidate_score,
                    current_score,
                )

        if isinstance(self.repo, VersionedRepository):
            return await self.repo.save_graph_if_revision(
                current,
                expected_revision=graph.revision,
            )
        await self.repo.save_graph(current)
        return current

    async def _record_event(
        self,
        graph_id: str,
        round_index: int,
        outcome: str,
        current_score: float,
        candidate_score: float | None,
        edit_count: int,
    ) -> None:
        """Persist a round decision when the repository supports audit events."""
        if isinstance(self.repo, EvolutionAuditRepository):
            await self.repo.append_evolution_event(
                EvolutionEvent(
                    graph_id=graph_id,
                    round_index=round_index,
                    outcome=outcome,
                    current_score=current_score,
                    candidate_score=candidate_score,
                    edit_count=edit_count,
                    created_at=time.time(),
                )
            )

    async def collect_diagnostic_traces(self, graph: ProceduralGraph) -> list[Trajectory]:
        """Run the agent on each training task; collect trajectories."""
        return (await self.runner.run_all(graph, self.train)).trajectories

    async def score_validation(self, graph: ProceduralGraph) -> float:
        """Mean score across validation tasks for `graph`."""
        return (await self.runner.run_all(graph, self.val)).mean_score


__all__ = [
    "EvolutionEngine",
    "RejectionMemory",
    "validate_candidate",
]

"""Algorithm 1 (paper §3.3): greedy self-evolution with rejection memory.

For k in 1..K:
  1. Diagnostic rollout on the training tasks.
  2. The refiner proposes edits from the traces and the rejection memory.
  3. The candidate is built and checked structurally.
  4. The acceptance gate compares candidate and incumbent validation
     rollouts; a rejected candidate enters the rejection memory.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import structlog

from methodos.adapter import Solver
from methodos.domain.edits import Edit
from methodos.domain.schema import ProceduralGraph
from methodos.evolution.gate import AcceptanceGate, MeanScoreGate, StructuralCheck
from methodos.evolution.memory import RejectionMemory
from methodos.evolution.refiner import Refiner
from methodos.evolution.rollout import (
    ActionExecutor,
    NullActionExecutor,
    RolloutBatch,
    RolloutRunner,
)
from methodos.llm import LLMClient
from methodos.storage import (
    EvolutionAuditRepository,
    EvolutionEvent,
    Repository,
    Task,
    Trajectory,
    VersionedRepository,
)

logger = structlog.get_logger(__name__)


class RoundOutcome(StrEnum):
    """Decision recorded for one evolution round (persisted wire values)."""

    ACCEPTED = "accepted"
    REJECTED_STRUCTURAL = "rejected_structural"
    REJECTED_SCORE = "rejected_score"


@dataclass(frozen=True, slots=True, kw_only=True)
class EvolutionState:
    """The incumbent graph and its validation rollouts.

    Attributes:
        graph: Current graph.
        validation: Validation rollouts of `graph`.
    """

    graph: ProceduralGraph
    validation: RolloutBatch


class EvolutionEngine:
    """Orchestrates Algorithm 1 over a training and a validation task set.

    Attributes:
        repo: Persistence port for the final graph and round decisions.
        train: Tasks used to collect diagnostic traces.
        val: Tasks used to score candidate graphs.
        rounds: Number of evolution rounds K.
        runner: Runs the guided agent on tasks.
        refiner: Proposes edits.
        structure: Builds and structurally checks candidates.
        gate: Accepts or rejects structurally sound candidates.
        rejection: Rejection memory shown to the refiner.
    """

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
        gate: AcceptanceGate | None = None,
    ) -> None:
        """Initialize the evolution engine.

        Args:
            llm: LLM backend for refiner and guidance prompts.
            repo: Persistence port for graphs and evolution events.
            train_tasks: Tasks used to collect diagnostic traces.
            val_tasks: Tasks used to score candidate graphs.
            solver: Host agent decision function.
            k_rounds: Number of evolution rounds.
            l_max_tokens: Refiner context budget.
            rejection_memory_size: Capacity of the rejection FIFO.
            allow_cycles: Permit cycles in candidate graphs.
            max_steps: Per-rollout step cap.
            action_executor: Host environment strategy for executing actions.
            gate: Acceptance rule; defaults to the paper's `MeanScoreGate`.

        Raises:
            ValueError: If `k_rounds`, `l_max_tokens` or `max_steps` is not
                positive.
        """
        if k_rounds <= 0:
            raise ValueError(f"k_rounds must be positive, got {k_rounds}")
        if l_max_tokens <= 0:
            raise ValueError(f"l_max_tokens must be positive, got {l_max_tokens}")
        if max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {max_steps}")
        self.repo = repo
        self.train: list[Task] = list(train_tasks)
        self.val: list[Task] = list(val_tasks)
        self.rounds = k_rounds
        self.runner = RolloutRunner(
            solver=solver,
            llm=llm,
            max_steps=max_steps,
            action_executor=action_executor or NullActionExecutor(),
        )
        self.refiner = Refiner(llm=llm, context_tokens=l_max_tokens)
        self.structure = StructuralCheck(allow_cycles=allow_cycles)
        self.gate: AcceptanceGate = gate or MeanScoreGate()
        self.rejection = RejectionMemory(max_size=rejection_memory_size)

    async def run(self, graph: ProceduralGraph) -> ProceduralGraph:
        """Run K rounds of evolution and persist the retained graph.

        Args:
            graph: Starting graph.

        Returns:
            The last accepted graph, or the starting graph's copy when no
            candidate was accepted, as persisted.
        """
        state = EvolutionState(graph=graph, validation=await self.evaluate(graph))
        logger.info(
            "evolution_started",
            graph_id=graph.id,
            rounds=self.rounds,
            val_score=state.validation.mean_score,
        )
        for round_index in range(1, self.rounds + 1):
            state = await self.run_round(graph.id, round_index, state)
        logger.info("evolution_finished", graph_id=graph.id, val_score=state.validation.mean_score)
        return await self.persist(state.graph, expected_revision=graph.revision)

    async def run_round(
        self, graph_id: str, round_index: int, state: EvolutionState
    ) -> EvolutionState:
        """Run one round and return the state it leaves behind.

        Args:
            graph_id: Id of the graph being evolved, for audit events.
            round_index: One-based round number.
            state: Incumbent graph and its validation rollouts.

        Returns:
            The new incumbent when the candidate is accepted, else `state`.
        """
        traces = await self.collect_diagnostic_traces(state.graph)
        edits = await self.refiner.propose(
            graph=state.graph, traces=traces, rejected=self.rejection.snapshot()
        )
        current_score = state.validation.mean_score
        candidate = self.structure.candidate(state.graph, edits)
        if candidate is None:
            self.rejection.add(edits, current_score)
            await self.record(
                graph_id, round_index, RoundOutcome.REJECTED_STRUCTURAL, current_score, None, edits
            )
            return state
        validation = await self.evaluate(candidate)
        if self.gate.accepts(candidate=validation, incumbent=state.validation):
            await self.record(
                graph_id,
                round_index,
                RoundOutcome.ACCEPTED,
                current_score,
                validation.mean_score,
                edits,
            )
            return EvolutionState(graph=candidate, validation=validation)
        self.rejection.add(edits, validation.mean_score)
        await self.record(
            graph_id,
            round_index,
            RoundOutcome.REJECTED_SCORE,
            current_score,
            validation.mean_score,
            edits,
        )
        return state

    async def record(
        self,
        graph_id: str,
        round_index: int,
        outcome: RoundOutcome,
        current_score: float,
        candidate_score: float | None,
        edits: Sequence[Edit],
    ) -> None:
        """Log a round decision and persist it when the repository audits events.

        Args:
            graph_id: Id of the graph being evolved.
            round_index: One-based round number.
            outcome: The decision.
            current_score: Incumbent validation score before the round.
            candidate_score: Candidate validation score, if it was evaluated.
            edits: The candidate's edits.
        """
        logger.info(
            "evolution_round_decided",
            graph_id=graph_id,
            round_index=round_index,
            outcome=outcome.value,
            current_score=current_score,
            candidate_score=candidate_score,
            edit_count=len(edits),
        )
        if isinstance(self.repo, EvolutionAuditRepository):
            await self.repo.append_evolution_event(
                EvolutionEvent(
                    graph_id=graph_id,
                    round_index=round_index,
                    outcome=outcome.value,
                    current_score=current_score,
                    candidate_score=candidate_score,
                    edit_count=len(edits),
                    created_at=time.time(),
                )
            )

    async def persist(self, graph: ProceduralGraph, *, expected_revision: int) -> ProceduralGraph:
        """Save the retained graph, compare-and-swap when the repository is versioned.

        Args:
            graph: Graph to save.
            expected_revision: Revision of the starting graph.

        Returns:
            The saved graph.
        """
        if isinstance(self.repo, VersionedRepository):
            saved = await self.repo.save_graph_if_revision(
                graph, expected_revision=expected_revision
            )
        else:
            await self.repo.save_graph(graph)
            saved = graph
        logger.info("evolved_graph_saved", graph_id=saved.id, revision=saved.revision)
        return saved

    async def collect_diagnostic_traces(self, graph: ProceduralGraph) -> list[Trajectory]:
        """Run the agent on each training task and return the trajectories.

        Args:
            graph: Graph that guides the agent.

        Returns:
            One trajectory per training task.
        """
        return (await self.runner.run_all(graph, self.train)).trajectories

    async def evaluate(self, graph: ProceduralGraph) -> RolloutBatch:
        """Run the agent on each validation task.

        Args:
            graph: Graph that guides the agent.

        Returns:
            One rollout per validation task.
        """
        return await self.runner.run_all(graph, self.val)


__all__ = ["EvolutionEngine", "EvolutionState", "RoundOutcome"]

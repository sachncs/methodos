"""Algorithm 1 (paper §3.3): greedy self-evolution with rejection memory.

For k in 1..K:
  1. Diagnostic rollout on the next sequential stride of training tasks.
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
from methodos.evolution.memory import Rejection, RejectionMemory
from methodos.evolution.refiner import Refiner
from methodos.evolution.rollout import (
    ActionExecutor,
    BinaryScorer,
    NullActionExecutor,
    RolloutBatch,
    RolloutRunner,
    TaskScorer,
)
from methodos.llm import LLMClient
from methodos.storage import EvolutionEvent, Repository, Task, Trajectory

logger = structlog.get_logger(__name__)


class RoundOutcome(StrEnum):
    """Decision recorded for one evolution round (persisted wire values)."""

    ACCEPTED = "accepted"
    REJECTED_STRUCTURAL = "rejected_structural"
    REJECTED_SCORE = "rejected_score"


@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingStrides:
    """Selects the training batch `B_k` of each round (Algorithm 1, line 5).

    The training split is consumed in sequential strides of `stride` tasks
    (paper App. B.1): round 1 takes the first `stride` tasks, round 2 the
    next `stride`, and so on, wrapping around to the start of the split when
    it is exhausted.

    Attributes:
        tasks: The training split `D_train`, in order.
        stride: Tasks per batch; `None` uses the whole split every round.
    """

    tasks: tuple[Task, ...]
    stride: int | None = None

    def __post_init__(self) -> None:
        """Reject non-positive strides.

        Raises:
            ValueError: If `stride` is not positive.
        """
        if self.stride is not None and self.stride <= 0:
            raise ValueError(f"stride must be positive, got {self.stride}")

    def batch(self, round_index: int) -> list[Task]:
        """Return the training batch of a round.

        Args:
            round_index: One-based round number `k`.

        Returns:
            `min(stride, len(tasks))` consecutive tasks starting at
            `(k - 1) * stride`, wrapping around the end of the split.
        """
        count = len(self.tasks)
        if count == 0:
            return []
        size = count if self.stride is None else min(self.stride, count)
        start = ((round_index - 1) * size) % count
        return [self.tasks[(start + offset) % count] for offset in range(size)]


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
        train: Training split and its per-round batch selection.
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
        l_max_tokens: int = Refiner.DEFAULT_L_MAX_TOKENS,
        rejection_memory_size: int = 32,
        allow_cycles: bool = False,
        max_steps: int = 50,
        action_executor: ActionExecutor | None = None,
        gate: AcceptanceGate | None = None,
        train_batch_size: int | None = None,
        scorer: TaskScorer | None = None,
    ) -> None:
        """Initialize the evolution engine.

        Args:
            llm: LLM backend for refiner and guidance prompts.
            repo: Persistence port for graphs and evolution events.
            train_tasks: Tasks used to collect diagnostic traces.
            val_tasks: Tasks used to score candidate graphs.
            solver: Host agent decision function.
            k_rounds: Number of evolution rounds.
            l_max_tokens: Refiner trace budget `L_max` in tokens.
            rejection_memory_size: Capacity of the rejection FIFO.
            allow_cycles: Permit cycles in candidate graphs.
            max_steps: Per-rollout step cap.
            action_executor: Host environment strategy for executing actions.
            gate: Acceptance rule; defaults to the paper's `MeanScoreGate`.
            train_batch_size: Stride `S` of training tasks per round; `None`
                runs the whole training split every round.
            scorer: Task scorer in `[0, 1]`; defaults to `BinaryScorer`.

        Raises:
            ValueError: If `k_rounds`, `l_max_tokens`, `max_steps` or
                `train_batch_size` is not positive.
        """
        if k_rounds <= 0:
            raise ValueError(f"k_rounds must be positive, got {k_rounds}")
        if l_max_tokens <= 0:
            raise ValueError(f"l_max_tokens must be positive, got {l_max_tokens}")
        if max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {max_steps}")
        self.repo = repo
        self.train = TrainingStrides(tasks=tuple(train_tasks), stride=train_batch_size)
        self.val: list[Task] = list(val_tasks)
        self.rounds = k_rounds
        self.runner = RolloutRunner(
            solver=solver,
            llm=llm,
            max_steps=max_steps,
            action_executor=action_executor or NullActionExecutor(),
            scorer=scorer or BinaryScorer(),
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
            revision=graph.revision,
            rounds=self.rounds,
            train_size=len(self.train.tasks),
            val_size=len(self.val),
            gate=type(self.gate).__name__,
            val_score=state.validation.mean_score,
        )
        state = await self.run_rounds(graph, state)
        logger.info(
            "evolution_finished",
            graph_id=graph.id,
            rounds=self.rounds,
            val_score=state.validation.mean_score,
            rejections=len(self.rejection),
        )
        return await self.persist(state.graph, expected_revision=graph.revision)

    async def run_rounds(self, graph: ProceduralGraph, state: EvolutionState) -> EvolutionState:
        """Run every round, saving accepted progress if a round raises.

        When a round raises after an earlier round replaced the incumbent,
        the incumbent is saved (with the same compare-and-swap as a finished
        run) before the exception propagates, so accepted edits survive LLM
        failures, budget exhaustion and scorer errors.

        Args:
            graph: Starting graph.
            state: Incumbent state before the first round.

        Returns:
            The state after the last round.

        Raises:
            Exception: Whatever a round raised, after accepted progress is saved.
        """
        for round_index in range(1, self.rounds + 1):
            try:
                state = await self.run_round(graph.id, round_index, state)
            except Exception:
                logger.exception(
                    "evolution_aborted",
                    graph_id=graph.id,
                    round_index=round_index,
                    progress_saved=state.graph is not graph,
                )
                if state.graph is not graph:
                    await self.persist(state.graph, expected_revision=graph.revision)
                raise
        return state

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
        logger.info(
            "evolution_round_started",
            graph_id=graph_id,
            round_index=round_index,
            current_score=state.validation.mean_score,
        )
        traces = await self.collect_diagnostic_traces(state.graph, round_index)
        edits = await self.refiner.propose(
            graph=state.graph, traces=traces, rejected=self.rejection.snapshot()
        )
        current_score = state.validation.mean_score
        prepared = self.structure.prepare(state.graph, edits)
        candidate = prepared.graph
        if candidate is None:
            self.rejection.add(Rejection(edits=tuple(edits), diagnostics=prepared.diagnostics))
            await self.record(
                graph_id,
                round_index,
                RoundOutcome.REJECTED_STRUCTURAL,
                current_score,
                None,
                edits,
                diagnostics=prepared.diagnostics,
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
        self.rejection.add(Rejection(edits=tuple(edits), val_score=validation.mean_score))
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
        *,
        diagnostics: Sequence[str] = (),
    ) -> None:
        """Log a round decision and persist it as an evolution event.

        Emits `evolution_round_accepted` or `evolution_round_rejected`.

        Args:
            graph_id: Id of the graph being evolved.
            round_index: One-based round number.
            outcome: The decision.
            current_score: Incumbent validation score before the round.
            candidate_score: Candidate validation score, if it was evaluated.
            edits: The candidate's edits.
            diagnostics: Structural-failure diagnostics of a rejected candidate.
        """
        event = (
            "evolution_round_accepted"
            if outcome is RoundOutcome.ACCEPTED
            else "evolution_round_rejected"
        )
        logger.info(
            event,
            graph_id=graph_id,
            round_index=round_index,
            outcome=outcome.value,
            current_score=current_score,
            candidate_score=candidate_score,
            edit_count=len(edits),
            edit_kinds=[edit.kind for edit in edits],
            diagnostics=list(diagnostics),
        )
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
        """Save the retained graph with a compare-and-swap on its starting revision.

        Args:
            graph: Graph to save.
            expected_revision: Revision of the starting graph.

        Returns:
            The saved graph.
        """
        saved = await self.repo.save_graph_if_revision(graph, expected_revision=expected_revision)
        logger.info("evolved_graph_saved", graph_id=saved.id, revision=saved.revision)
        return saved

    async def collect_diagnostic_traces(
        self, graph: ProceduralGraph, round_index: int
    ) -> list[Trajectory]:
        """Run the agent on the round's training batch and return the trajectories.

        Args:
            graph: Graph that guides the agent.
            round_index: One-based round number selecting the batch.

        Returns:
            One trajectory per task of the training batch.
        """
        return (await self.runner.run_all(graph, self.train.batch(round_index))).trajectories

    async def evaluate(self, graph: ProceduralGraph) -> RolloutBatch:
        """Run the agent on each validation task.

        Args:
            graph: Graph that guides the agent.

        Returns:
            One rollout per validation task.
        """
        return await self.runner.run_all(graph, self.val)


__all__ = ["EvolutionEngine", "EvolutionState", "RoundOutcome", "TrainingStrides"]

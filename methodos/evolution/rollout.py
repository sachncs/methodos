"""Diagnostic and validation rollouts of the guided agent (Algorithm 1)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import ClassVar, Protocol, runtime_checkable

import structlog

from methodos.adapter import PGAdapter, Solver
from methodos.domain.schema import ProceduralGraph
from methodos.llm import LLMClient
from methodos.storage import Task, Trajectory

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class RolloutResult:
    """Outcome of running the agent on a single task.

    Attributes:
        trajectory: The recorded steps and final task score `S_i` in `[0, 1]`.
        success: Whether the environment signalled success.
    """

    trajectory: Trajectory
    success: bool

    def __post_init__(self) -> None:
        """Reject scores outside the paper's `[0, 1]` range.

        Raises:
            ValueError: If the trajectory score is not a number in `[0, 1]`.
        """
        if not 0.0 <= self.trajectory.score <= 1.0:
            raise ValueError(f"task score must be in [0, 1], got {self.trajectory.score}")

    @property
    def score(self) -> float:
        """Return the task score, which may be fractional."""
        return self.trajectory.score


@dataclass(frozen=True, slots=True, kw_only=True)
class RolloutBatch:
    """Results of running the agent on a task set.

    Attributes:
        results: One result per task, in task order.
    """

    results: tuple[RolloutResult, ...]

    @property
    def trajectories(self) -> list[Trajectory]:
        """Return the trajectories in task order."""
        return [result.trajectory for result in self.results]

    @property
    def scores(self) -> list[float]:
        """Return the per-task scores in task order."""
        return [result.score for result in self.results]

    @property
    def mean_score(self) -> float:
        """Return the mean score; 0.0 for an empty batch."""
        return sum(self.scores) / max(1, len(self.results))


@runtime_checkable
class ActionExecutor(Protocol):
    """Strategy for executing a solver action in the host environment."""

    async def execute(self, action: str) -> str:
        """Execute `action` and return the resulting observation.

        Args:
            action: Action emitted by the solver.

        Returns:
            The observation; `RolloutRunner.TERMINATE_SUCCESS` or
            `RolloutRunner.TERMINATE_FAILURE` ends the rollout.
        """
        ...


@runtime_checkable
class TaskScorer(Protocol):
    """Strategy for scoring a finished rollout with `S_i in [0, 1]` (paper §3.3)."""

    async def score(self, task: Task, steps: Sequence[tuple[str, str]], success: bool) -> float:
        """Return the task score of a finished rollout.

        Args:
            task: The task, including its `expected` outcome.
            steps: The recorded action/observation pairs.
            success: Whether the environment signalled success.

        Returns:
            A score in `[0, 1]`; fractional scores such as token F1 are allowed.
        """
        ...


class BinaryScorer:
    """Default scorer: 1.0 when the environment signalled success, else 0.0."""

    async def score(self, task: Task, steps: Sequence[tuple[str, str]], success: bool) -> float:
        """Return 1.0 for a success and 0.0 otherwise."""
        del task, steps
        return 1.0 if success else 0.0


class NullActionExecutor:
    """Default executor used when callers only need the loop wiring.

    It returns an empty observation, which the rollout treats as "no terminal
    signal": the loop continues until `max_steps` or a doom loop.
    """

    async def execute(self, action: str) -> str:
        """Return an empty observation without invoking external tools."""
        del action
        return ""


@dataclass(frozen=True, slots=True, kw_only=True)
class RolloutRunner:
    """Runs the guided agent on tasks until success, failure or `max_steps`.

    Attributes:
        solver: Host agent decision function.
        llm: Backend for guidance generation.
        max_steps: Per-rollout step cap.
        guidance_hops: Neighbourhood radius for guidance.
        trajectory_window: Recent steps included in the guidance prompt.
        action_executor: Host environment strategy for executing actions.
        scorer: Scores each finished rollout in `[0, 1]`.
    """

    TERMINATE_SUCCESS: ClassVar[str] = "__methodos_success__"
    TERMINATE_FAILURE: ClassVar[str] = "__methodos_failure__"

    solver: Solver
    llm: LLMClient
    max_steps: int = 50
    guidance_hops: int = 2
    trajectory_window: int = 3
    action_executor: ActionExecutor = field(default_factory=NullActionExecutor)
    scorer: TaskScorer = field(default_factory=BinaryScorer)

    async def run(self, graph: ProceduralGraph, task: Task) -> RolloutResult:
        """Run the agent on one task through a fresh `PGAdapter`.

        The rollout stops on a terminal observation, after `max_steps`, or
        when the solver repeats its previous action (a doom loop).

        Args:
            graph: Graph that guides the agent.
            task: Task to solve.

        Returns:
            The trajectory with its score and whether it succeeded.

        Raises:
            ValueError: If the scorer returns a score outside `[0, 1]`.
        """
        adapter = PGAdapter(
            solver=self.solver,
            graph=graph,
            llm=self.llm,
            guidance_hops=self.guidance_hops,
            trajectory_window=self.trajectory_window,
        )
        steps: list[tuple[str, str]] = []
        last_action = "Start"
        success = False
        for _ in range(self.max_steps):
            action = await adapter.step(query=task.query, trajectory=steps)
            if action == last_action and steps:
                logger.warning("rollout_doom_loop_aborted", graph_id=graph.id, action=action)
                break
            observation = await self.action_executor.execute(action)
            steps.append((action, observation))
            last_action = action
            if observation == self.TERMINATE_SUCCESS:
                success = True
                break
            if observation == self.TERMINATE_FAILURE:
                break
        score = await self.scorer.score(task, steps, success)
        result = RolloutResult(
            trajectory=Trajectory(task=task, steps=tuple(steps), score=score), success=success
        )
        logger.debug(
            "rollout_completed",
            graph_id=graph.id,
            success=success,
            score=score,
            step_count=len(steps),
        )
        return result

    async def run_all(self, graph: ProceduralGraph, tasks: Sequence[Task]) -> RolloutBatch:
        """Run the agent on each task in order.

        Args:
            graph: Graph that guides the agent.
            tasks: Tasks to solve.

        Returns:
            One result per task.
        """
        batch = RolloutBatch(results=tuple([await self.run(graph, task) for task in tasks]))
        logger.info(
            "rollout_batch_completed",
            graph_id=graph.id,
            task_count=len(batch.results),
            mean_score=batch.mean_score,
        )
        return batch


__all__ = [
    "ActionExecutor",
    "BinaryScorer",
    "NullActionExecutor",
    "RolloutBatch",
    "RolloutResult",
    "RolloutRunner",
    "TaskScorer",
]

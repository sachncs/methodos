"""Storage contracts shared by every graph-store backend.

This module defines what the backends persist and promise, without any I/O:

- Records: `Task`, `Trajectory`, `EvolutionEvent` and `ScoredMatch`.
- Errors: `GraphAlreadyExistsError`, `GraphRevisionConflictError` and
  `CorruptRecordError`.
- `StorageComponent`: validation of user-controlled names used in storage keys.
- Capability protocols: `Repository` (the full graph-store contract that every
  backend implements), `RateLimiter` (shared request windows) and
  `BackupStore` (verified local backups).
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Protocol, runtime_checkable

import structlog

from methodos.domain.schema import ProceduralGraph

__all__ = [
    "BackupStore",
    "CorruptRecordError",
    "EvolutionEvent",
    "GraphAlreadyExistsError",
    "GraphRevisionConflictError",
    "RateLimiter",
    "Repository",
    "ScoredMatch",
    "StorageComponent",
    "Task",
    "Trajectory",
]


logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class Task:
    """A task the agent must solve.

    Attributes:
        query: The user-facing task description.
        expected: Opaque expected outcome for scoring (callable, string,
            dict, etc.). Caller-defined.
    """

    query: str
    expected: Any = None


@dataclass(frozen=True, slots=True)
class Trajectory:
    """A recorded agent trajectory on a task.

    Attributes:
        task: The task that was attempted.
        steps: `((action, observation), ...)` in order.
        score: Numeric outcome in `[0.0, 1.0]`.
    """

    task: Task
    steps: tuple[tuple[str, str], ...]
    score: float

    def to_json(self) -> str:
        """Encode the trajectory as its persisted JSON body.

        Only the task query is stored; `Task.expected` is a scoring-time value.

        Returns:
            The JSON object with `task_query`, `score` and `steps`.
        """
        return json.dumps(
            {
                "task_query": self.task.query,
                "score": self.score,
                "steps": [list(step) for step in self.steps],
            }
        )

    @classmethod
    def from_json(cls, body: str) -> Trajectory:
        """Decode a persisted JSON body written by `to_json`.

        Args:
            body: The stored JSON object.

        Returns:
            The decoded trajectory.

        Raises:
            ValueError: If `body` is not valid JSON.
            KeyError: If a required field is missing.
            TypeError: If a field has the wrong shape.
            IndexError: If a step is not an `(action, observation)` pair.
        """
        record = json.loads(body)
        return cls(
            task=Task(query=record["task_query"]),
            steps=tuple((step[0], step[1]) for step in record["steps"]),
            score=record["score"],
        )


@dataclass(frozen=True, slots=True)
class EvolutionEvent:
    """One durable decision made during an evolution run.

    Attributes:
        graph_id: Graph the decision applies to.
        round_index: Zero-based evolution round.
        outcome: Round outcome, such as `accepted` or `rejected_score`.
        current_score: Validation score of the retained graph.
        candidate_score: Validation score of the candidate, if it was scored.
        edit_count: Number of edits the refiner proposed.
        created_at: Unix timestamp of the decision.
    """

    graph_id: str
    round_index: int
    outcome: str
    current_score: float
    candidate_score: float | None
    edit_count: int
    created_at: float


@dataclass(frozen=True, slots=True)
class ScoredMatch:
    """One result of a vector-index query.

    Attributes:
        key: Identifier the vector was stored under.
        score: Cosine similarity to the query vector.
    """

    key: str
    score: float


class GraphAlreadyExistsError(RuntimeError):
    """Raised when an atomic graph creation finds an existing id."""


class GraphRevisionConflictError(RuntimeError):
    """Raised when a compare-and-swap graph update sees a stale revision."""

    @classmethod
    def detected(
        cls,
        *,
        backend: str,
        graph_id: str,
        expected_revision: int,
        current_revision: int,
    ) -> GraphRevisionConflictError:
        """Log a lost compare-and-swap race and return the error to raise.

        Args:
            backend: Storage backend that detected the conflict.
            graph_id: Identifier of the graph.
            expected_revision: Revision the caller last read.
            current_revision: Revision actually stored.

        Returns:
            The error describing the conflict.
        """
        logger.warning(
            "graph_revision_conflict",
            backend=backend,
            graph_id=graph_id,
            expected_revision=expected_revision,
            current_revision=current_revision,
        )
        return cls(
            f"graph {graph_id!r} revision changed from {expected_revision} to {current_revision}"
        )


class CorruptRecordError(RuntimeError):
    """Raised when persisted JSON or SQLite graph data cannot be validated."""


class StorageComponent:
    """Validation for user-controlled names used in storage paths and keys.

    Attributes:
        PATTERN: Accepted names: an alphanumeric first character followed by
            at most 127 letters, digits, `_`, `.` or `-`.
    """

    PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")

    @classmethod
    def validate(cls, value: str, *, field: str) -> str:
        """Return `value` when it is a safe storage name.

        Args:
            value: The user-controlled name.
            field: Field name used in the error message.

        Returns:
            The unchanged value.

        Raises:
            ValueError: If `value` does not match `PATTERN`.
        """
        if cls.PATTERN.fullmatch(value) is None:
            raise ValueError(f"invalid {field}: {value!r}")
        return value


@runtime_checkable
class Repository(Protocol):
    """Async graph-store contract implemented by every storage backend.

    Graphs carry an integer revision that each successful write advances, so
    callers can use compare-and-swap updates. `read_trajectories` and
    `read_evolution_events` return async iterators.
    """

    async def initialize(self) -> None:
        """Open connections and validate the storage schema; idempotent."""
        ...

    async def close(self) -> None:
        """Release storage resources; idempotent."""
        ...

    async def load_graph(self, graph_id: str) -> ProceduralGraph:
        """Load the graph identified by `graph_id`.

        Args:
            graph_id: Identifier of the graph.

        Returns:
            The stored graph.

        Raises:
            FileNotFoundError: If the graph does not exist.
        """
        ...

    async def save_graph(self, graph: ProceduralGraph) -> None:
        """Persist `graph`, replacing and advancing any stored revision.

        Args:
            graph: Graph to store; its `revision` is updated in place.
        """
        ...

    async def create_graph(self, graph: ProceduralGraph) -> None:
        """Persist `graph`, failing if its id already exists.

        Args:
            graph: Graph to create.

        Raises:
            GraphAlreadyExistsError: If the id is taken.
        """
        ...

    async def save_graph_if_revision(
        self, graph: ProceduralGraph, expected_revision: int
    ) -> ProceduralGraph:
        """Save only when the stored revision equals `expected_revision`.

        Args:
            graph: Replacement graph.
            expected_revision: Revision the caller last read.

        Returns:
            The saved graph with its new revision.

        Raises:
            FileNotFoundError: If the graph does not exist.
            GraphRevisionConflictError: If the stored revision differs.
        """
        ...

    async def snapshot(self, graph_id: str, tag: str) -> None:
        """Persist a tagged snapshot of the current state of `graph_id`.

        Args:
            graph_id: Identifier of the graph.
            tag: Snapshot name; validated by `StorageComponent`.
        """
        ...

    async def snapshot_if_revision(
        self,
        graph_id: str,
        tag: str,
        *,
        expected_revision: int,
    ) -> None:
        """Persist a snapshot only when the graph revision is unchanged.

        Args:
            graph_id: Identifier of the graph.
            tag: Snapshot name; validated by `StorageComponent`.
            expected_revision: Revision the caller last read.
        """
        ...

    async def restore_snapshot(
        self,
        graph_id: str,
        tag: str,
        *,
        expected_revision: int | None = None,
    ) -> ProceduralGraph:
        """Restore a snapshot as a new graph revision.

        Args:
            graph_id: Identifier of the graph.
            tag: Snapshot name.
            expected_revision: Revision the caller last read, if guarded.

        Returns:
            The restored graph with its new revision.
        """
        ...

    async def append_trajectory(self, graph_id: str, split: str, trajectory: Trajectory) -> None:
        """Append `trajectory` to the named `split` for `graph_id`.

        Args:
            graph_id: Identifier of the graph.
            split: Trajectory split, such as `train` or `val`.
            trajectory: Trajectory to append.
        """
        ...

    def read_trajectories(self, graph_id: str, split: str) -> AsyncIterator[Trajectory]:
        """Yield trajectories for `graph_id` from `split`, oldest first.

        Args:
            graph_id: Identifier of the graph.
            split: Trajectory split.

        Returns:
            An async iterator over the stored trajectories.
        """
        ...

    async def append_evolution_event(self, event: EvolutionEvent) -> None:
        """Append one immutable evolution decision.

        Args:
            event: Decision to record.
        """
        ...

    def read_evolution_events(self, graph_id: str) -> AsyncIterator[EvolutionEvent]:
        """Yield evolution decisions for `graph_id`, oldest first.

        Args:
            graph_id: Identifier of the graph.

        Returns:
            An async iterator over the recorded decisions.
        """
        ...


@runtime_checkable
class RateLimiter(Protocol):
    """Capability for request rate limits shared across service processes."""

    async def consume_rate_limit(self, key: str, limit: int) -> tuple[bool, int]:
        """Consume one request in the current one-minute window of `key`.

        Args:
            key: Rate-limit bucket, such as a tenant or API key.
            limit: Requests allowed per window.

        Returns:
            `(allowed, retry_after_seconds)`.
        """
        ...


@runtime_checkable
class BackupStore(Protocol):
    """Capability for creating, verifying and restoring local backups."""

    async def backup_to(self, destination: Path) -> None:
        """Create an atomic, integrity-checked backup at `destination`.

        Args:
            destination: Path of the new backup file.
        """
        ...

    async def verify_backup(self, database_path: Path) -> None:
        """Verify an existing backup's integrity and schema version.

        Args:
            database_path: Path of the backup file.
        """
        ...

    async def restore_backup_to(self, source: Path, destination: Path) -> None:
        """Restore a verified backup to a new path without overwriting.

        Args:
            source: Path of the verified backup.
            destination: Path of the database to create.
        """
        ...

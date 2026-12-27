"""Shared test doubles and builders for `methodos` tests.

- `ScriptedLLM`: `LLMClient` returning canned responses in order.
- `SequenceSolver`: `Solver` that returns a different action each call.
- `StaticSolver`: `Solver` that returns a fixed action.
- `InMemoryRepository`: in-process implementation of the `Repository` protocol.
- `SampleGraphs`: shared graph builders.

The module defines no pytest fixtures: fixtures live as methods on the test
classes that use them.
"""

from __future__ import annotations

import importlib.util
from collections.abc import AsyncIterator, Sequence
from typing import Any

from pydantic import BaseModel

from methodos.adapter import AgentState
from methodos.domain.schema import (
    Attribute,
    Edge,
    Node,
    ProceduralGraph,
    Relation,
)
from methodos.llm import LLMClient
from methodos.storage import (
    EvolutionEvent,
    GraphAlreadyExistsError,
    GraphRevisionConflictError,
    Trajectory,
)

# Modules that import the optional `eval` extra are skipped at collection
# time when it is not installed, so `pytest` works with only `[dev]`.
collect_ignore = (
    []
    if importlib.util.find_spec("datasets") is not None
    else ["test_eval_hotpotqa.py", "test_live_llm.py"]
)


class ScriptedLLM(LLMClient):
    """Scripted `LLMClient` returning canned responses in order.

    Records every call in `self.calls`. When the response queue is
    empty, returns the empty string so the adapter cache key remains
    deterministic without raising.
    """

    def __init__(self, responses: Sequence[str] = ()) -> None:
        self.responses: list[str] = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        *,
        system: str,
        user: str,
        json_schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
        budget_scope: str | None = None,
    ) -> str:
        self.calls.append(
            {
                "system": system,
                "user": user,
                "json_schema": json_schema,
                "temperature": temperature,
                "budget_scope": budget_scope,
            }
        )
        if not self.responses:
            return ""
        return self.responses.pop(0)

    async def close(self) -> None:
        """Release nothing; the double holds no resources."""


class SequenceSolver:
    """Solver that returns a different action on each call.

    After the supplied actions are exhausted, returns `"FINISH"`.
    Records every `AgentState` it sees in `states_seen`.
    """

    def __init__(self, actions: Sequence[str] = ()) -> None:
        self.actions: list[str] = list(actions)
        self.states_seen: list[AgentState] = []

    async def step(self, state: AgentState) -> str:
        self.states_seen.append(state)
        if not self.actions:
            return "FINISH"
        return self.actions.pop(0)


class StaticSolver:
    """Solver that returns the same fixed action regardless of state."""

    def __init__(self, action: str = "answer") -> None:
        self.action = action
        self.states_seen: list[AgentState] = []

    async def step(self, state: AgentState) -> str:
        self.states_seen.append(state)
        return self.action


class InMemoryRepository:
    """In-process `Repository` implementation for tests.

    Mirrors the revision semantics of the real backends: every successful write
    advances the stored revision. State lives in plain dicts and lists.
    """

    def __init__(self) -> None:
        self.graphs: dict[str, ProceduralGraph] = {}
        self.trajectories: list[tuple[str, str, Trajectory]] = []
        self.snapshots: list[tuple[str, str, ProceduralGraph]] = []
        self.evolution_events: list[EvolutionEvent] = []
        self.open = False

    async def initialize(self) -> None:
        self.open = True

    async def close(self) -> None:
        self.open = False

    async def load_graph(self, graph_id: str) -> ProceduralGraph:
        if graph_id not in self.graphs:
            raise FileNotFoundError(f"graph {graph_id!r} not found")
        return self.graphs[graph_id].model_copy(deep=True)

    async def save_graph(self, graph: ProceduralGraph) -> None:
        if graph.id in self.graphs:
            graph.revision = self.graphs[graph.id].revision + 1
        self.graphs[graph.id] = graph.model_copy(deep=True)

    async def create_graph(self, graph: ProceduralGraph) -> None:
        if graph.id in self.graphs:
            raise GraphAlreadyExistsError(f"graph {graph.id!r} already exists")
        self.graphs[graph.id] = graph.model_copy(deep=True)

    async def save_graph_if_revision(
        self, graph: ProceduralGraph, expected_revision: int
    ) -> ProceduralGraph:
        current = await self.load_graph(graph.id)
        self.require_revision(current, expected_revision)
        updated = graph.model_copy(update={"revision": current.revision + 1}, deep=True)
        self.graphs[graph.id] = updated.model_copy(deep=True)
        return updated

    async def snapshot(self, graph_id: str, tag: str) -> None:
        graph = await self.load_graph(graph_id)
        self.snapshots.append((graph_id, tag, graph))

    async def snapshot_if_revision(
        self,
        graph_id: str,
        tag: str,
        *,
        expected_revision: int,
    ) -> None:
        graph = await self.load_graph(graph_id)
        self.require_revision(graph, expected_revision)
        self.snapshots.append((graph_id, tag, graph))

    async def restore_snapshot(
        self,
        graph_id: str,
        tag: str,
        *,
        expected_revision: int | None = None,
    ) -> ProceduralGraph:
        current = await self.load_graph(graph_id)
        if expected_revision is not None:
            self.require_revision(current, expected_revision)
        tagged = [graph for gid, name, graph in self.snapshots if (gid, name) == (graph_id, tag)]
        if not tagged:
            raise FileNotFoundError(f"snapshot {tag!r} not found for graph {graph_id!r}")
        restored = tagged[-1].model_copy(update={"revision": current.revision + 1}, deep=True)
        self.graphs[graph_id] = restored.model_copy(deep=True)
        return restored

    @staticmethod
    def require_revision(graph: ProceduralGraph, expected_revision: int) -> None:
        if graph.revision != expected_revision:
            raise GraphRevisionConflictError(
                f"graph {graph.id!r} revision changed; expected "
                f"{expected_revision}, found {graph.revision}"
            )

    async def append_trajectory(self, graph_id: str, split: str, trajectory: Trajectory) -> None:
        self.trajectories.append((graph_id, split, trajectory))

    async def read_trajectories(self, graph_id: str, split: str) -> AsyncIterator[Trajectory]:
        for gid, sp, traj in self.trajectories:
            if gid == graph_id and sp == split:
                yield traj

    async def append_evolution_event(self, event: EvolutionEvent) -> None:
        self.evolution_events.append(event)

    async def read_evolution_events(self, graph_id: str) -> AsyncIterator[EvolutionEvent]:
        for event in self.evolution_events:
            if event.graph_id == graph_id:
                yield event


class SampleGraphs:
    """Shared graph builders."""

    @staticmethod
    def three_node() -> ProceduralGraph:
        """Return the small `start -> search -> answer` graph used across many tests."""
        attr_search = Attribute(
            condition="need information",
            guidance="call search with focused query",
            pitfalls="do not search with the full question",
        )
        attr_answer = Attribute(
            condition="have enough information",
            guidance="synthesize a concise answer",
            pitfalls="do not repeat observations",
        )
        return ProceduralGraph(
            id="test",
            nodes={
                "start": Node(id="start", description="begin task"),
                "search": Node(id="search", description="search Wikipedia"),
                "answer": Node(id="answer", description="final answer"),
            },
            edges=[
                Edge(
                    src="start",
                    dst="search",
                    relation=Relation.LEADS_TO,
                    attribute=attr_search,
                ),
                Edge(
                    src="search",
                    dst="answer",
                    relation=Relation.LEADS_TO,
                    attribute=attr_answer,
                ),
            ],
            terminal_ids={"answer"},
            metadata={"purpose": "test"},
        )


__all__ = [
    "InMemoryRepository",
    "SampleGraphs",
    "ScriptedLLM",
    "SequenceSolver",
    "StaticSolver",
]

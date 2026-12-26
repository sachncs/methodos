"""Shared builders for storage backend tests."""

from __future__ import annotations

from methodos.domain.schema import Node, ProceduralGraph
from methodos.storage import Task, Trajectory


class StorageSamples:
    """Small graphs and trajectories for repository round trips."""

    @staticmethod
    def trajectory(query: str, score: float = 1.0) -> Trajectory:
        """Return a two-step trajectory for `query`."""
        return Trajectory(
            task=Task(query=query),
            steps=(("search", "found something"), ("answer", "done")),
            score=score,
        )

    @staticmethod
    def graph(graph_id: str = "test") -> ProceduralGraph:
        """Return a minimal two-node graph."""
        return ProceduralGraph(
            id=graph_id,
            nodes={"start": Node(id="start"), "answer": Node(id="answer")},
            edges=[],
            terminal_ids={"answer"},
        )

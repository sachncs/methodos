"""Structural analysis of a `ProceduralGraph`: reachability, cycles, validation.

All checks are deterministic and side-effect free. Reachability uses BFS and
cycle detection uses DFS three-color marking; cycle repair drops the
cycle-closing (back) edges that the same DFS finds.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import IntEnum

import structlog

from methodos.domain.schema import Edge, ProceduralGraph

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class StructuralIssue:
    """A single validation finding produced by `GraphAnalyzer.validate`.

    Attributes:
        code: Machine-readable identifier (e.g. `"unreachable_from_terminal"`).
        message: Human-readable description.
        node_id: Optional offending node id.
    """

    code: str
    message: str
    node_id: str | None = None

    def __repr__(self) -> str:
        """Return a readable representation including code and node id."""
        suffix = f" (node={self.node_id!r})" if self.node_id else ""
        return f"StructuralIssue[{self.code}]: {self.message}{suffix}"


class VisitColor(IntEnum):
    """DFS marking used by cycle detection."""

    WHITE = 0
    GRAY = 1
    BLACK = 2


@dataclass(frozen=True, slots=True, kw_only=True)
class CycleRepair:
    """Result of `GraphAnalyzer.repair_cycles`.

    Attributes:
        graph: The acyclic graph.
        removed: The cycle-closing edges that were dropped, in edge order.
    """

    graph: ProceduralGraph
    removed: tuple[Edge, ...] = ()


@dataclass(frozen=True, slots=True)
class GraphAnalyzer:
    """Structural queries over one graph.

    Attributes:
        graph: The graph under analysis.
    """

    graph: ProceduralGraph

    def adjacency(self) -> dict[str, list[str]]:
        """Return the directed adjacency map `src -> [dst, ...]`."""
        result: dict[str, list[str]] = {node_id: [] for node_id in self.graph.nodes}
        for edge in self.graph.edges:
            result[edge.src].append(edge.dst)
        return result

    def infer_terminals(self) -> set[str]:
        """Return the nodes with zero outgoing edges."""
        return set(self.graph.nodes) - {edge.src for edge in self.graph.edges}

    def has_path_to(self, src: str, targets: Iterable[str]) -> bool:
        """Return whether `src` has a directed path to any node in `targets`.

        Args:
            src: Start node; a member of `targets` trivially reaches it.
            targets: Candidate destination node ids.

        Returns:
            `True` if some target is reachable, `False` otherwise or when
            `src` is unknown.
        """
        target_set = set(targets)
        if src in target_set:
            return True
        if src not in self.graph.nodes:
            return False
        adjacency = self.adjacency()
        visited: set[str] = {src}
        queue: deque[str] = deque([src])
        while queue:
            for following in adjacency.get(queue.popleft(), ()):
                if following in target_set:
                    return True
                if following not in visited:
                    visited.add(following)
                    queue.append(following)
        return False

    def has_reachable_terminal(self, node_id: str) -> bool:
        """Return whether `node_id` can reach a declared terminal.

        Args:
            node_id: Start node.

        Returns:
            `False` when `node_id` is unknown or no terminal is declared.
        """
        if node_id not in self.graph.nodes or not self.graph.terminal_ids:
            return False
        return self.has_path_to(node_id, self.graph.terminal_ids)

    def has_cycle(self) -> bool:
        """Return whether the graph contains a directed cycle."""
        adjacency = self.adjacency()
        colors = dict.fromkeys(self.graph.nodes, VisitColor.WHITE)
        return any(
            colors[node_id] is VisitColor.WHITE and self.reaches_gray(node_id, adjacency, colors)
            for node_id in self.graph.nodes
        )

    def reaches_gray(
        self,
        node_id: str,
        adjacency: dict[str, list[str]],
        colors: dict[str, VisitColor],
    ) -> bool:
        """Depth-first visit of `node_id`; return whether a back edge is found.

        Args:
            node_id: Node to visit.
            adjacency: Adjacency map of the graph.
            colors: Mutable DFS marking shared across the traversal.

        Returns:
            `True` if the visit reaches a node still on the DFS stack.
        """
        pairs: set[tuple[str, str]] = set()
        self.collect_back_edges(node_id, adjacency, colors, pairs)
        return bool(pairs)

    def cycle_closing_pairs(self) -> set[tuple[str, str]]:
        """Return the `(src, dst)` pairs of the back edges of a deterministic DFS.

        The DFS starts from nodes in insertion order and follows edges in list
        order, so the same graph always yields the same pairs. Removing every
        edge between these pairs leaves the graph acyclic.

        Returns:
            The cycle-closing endpoint pairs; empty for an acyclic graph.
        """
        adjacency = self.adjacency()
        colors = dict.fromkeys(self.graph.nodes, VisitColor.WHITE)
        pairs: set[tuple[str, str]] = set()
        for node_id in self.graph.nodes:
            if colors[node_id] is VisitColor.WHITE:
                self.collect_back_edges(node_id, adjacency, colors, pairs)
        return pairs

    def collect_back_edges(
        self,
        node_id: str,
        adjacency: dict[str, list[str]],
        colors: dict[str, VisitColor],
        pairs: set[tuple[str, str]],
    ) -> None:
        """Depth-first visit of `node_id` that records every back edge.

        The walk keeps an explicit stack of `(node, remaining successors)`
        frames instead of recursing, so arbitrarily long paths cannot exceed
        the interpreter recursion limit. Successors are visited in adjacency
        order, matching a recursive DFS exactly.

        Args:
            node_id: Node to visit.
            adjacency: Adjacency map of the graph.
            colors: Mutable DFS marking shared across the traversal.
            pairs: Receives `(src, dst)` of each edge into a node on the stack.
        """
        colors[node_id] = VisitColor.GRAY
        stack: list[tuple[str, Iterator[str]]] = [(node_id, iter(adjacency.get(node_id, ())))]
        while stack:
            current, successors = stack[-1]
            following = next(successors, None)
            if following is None:
                colors[current] = VisitColor.BLACK
                stack.pop()
            elif colors[following] is VisitColor.GRAY:
                pairs.add((current, following))
            elif colors[following] is VisitColor.WHITE:
                colors[following] = VisitColor.GRAY
                stack.append((following, iter(adjacency.get(following, ()))))

    def repair_cycles(self) -> CycleRepair:
        """Return the graph without its cycle-closing edges (paper App. B.6).

        Every edge, of any relation, whose endpoints form a back edge of
        `cycle_closing_pairs` is removed.

        Returns:
            The acyclic graph and the removed edges; the graph is a copy of
            the input when it is already acyclic.
        """
        pairs = self.cycle_closing_pairs()
        if not pairs:
            return CycleRepair(graph=self.graph.model_copy())
        kept: list[Edge] = []
        removed: list[Edge] = []
        for edge in self.graph.edges:
            (removed if (edge.src, edge.dst) in pairs else kept).append(edge)
        logger.info(
            "graph_cycle_repaired",
            graph_id=self.graph.id,
            removed=[f"{edge.src}->{edge.dst} ({edge.relation.value})" for edge in removed],
        )
        return CycleRepair(
            graph=self.graph.model_copy(update={"edges": kept}), removed=tuple(removed)
        )

    def validate(self, *, allow_cycles: bool = False) -> list[StructuralIssue]:
        """Run the structural checks; an empty list means the graph is healthy.

        Every node must reach a terminal (declared, or inferred as a leaf when
        none is declared), and the graph must be acyclic unless
        `allow_cycles` is set. Edge endpoints and terminal membership are
        already enforced by the schema at construction time.

        Args:
            allow_cycles: Accept directed cycles.

        Returns:
            The issues found, unreachable nodes first.
        """
        if not self.graph.nodes:
            return []
        targets = self.graph.terminal_ids or self.infer_terminals()
        issues = [
            StructuralIssue(
                code="unreachable_from_terminal",
                message=f"node {node_id!r} cannot reach any terminal",
                node_id=node_id,
            )
            for node_id in self.graph.nodes
            if not self.has_path_to(node_id, targets)
        ]
        if not allow_cycles and self.has_cycle():
            issues.append(
                StructuralIssue(
                    code="cycle_detected",
                    message="graph contains a cycle and allow_cycles=False",
                )
            )
        if issues:
            logger.info(
                "graph_validation_failed",
                graph_id=self.graph.id,
                codes=sorted({issue.code for issue in issues}),
            )
        return issues


__all__ = ["CycleRepair", "GraphAnalyzer", "StructuralIssue", "VisitColor"]

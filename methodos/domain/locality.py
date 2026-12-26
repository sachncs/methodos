"""Locating the agent in a graph and extracting its neighbourhood (paper §3.2).

Guidance generation first matches the last action to a node, `Match(a, V)`,
then extracts that node's h-hop directed neighbourhood. When matching fails
the caller falls back to the full graph.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import structlog

from methodos.domain.schema import Node, ProceduralGraph

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class ActionMatcher:
    """Exact-match an action name to a node id (`Match(a, V)`)."""

    def match(self, action: str, nodes: Mapping[str, Node]) -> str | None:
        """Return the id of the node named `action`, or `None` on a miss.

        Args:
            action: Action name emitted by the agent.
            nodes: Graph nodes keyed by id.

        Returns:
            The matched node id, or `None`; the caller applies the paper's
            fallback to the full graph.
        """
        return action if action in nodes else None


@dataclass(frozen=True, slots=True, kw_only=True)
class NeighborhoodExtractor:
    """Extracts the h-hop directed subgraph around a node.

    Attributes:
        hops: Maximum directed distance from the root; must be non-negative.
    """

    hops: int = 2

    def __post_init__(self) -> None:
        """Reject negative hop counts.

        Raises:
            ValueError: If `hops` is negative.
        """
        if self.hops < 0:
            raise ValueError(f"hops must be non-negative, got {self.hops}")

    def extract(self, graph: ProceduralGraph, node_id: str) -> ProceduralGraph:
        """Return `node_id` and every node reachable from it within `hops` steps.

        Nodes keep the graph's insertion order and edges keep their list
        order, so the rendered subgraph is identical across processes. Edges
        are kept only when both endpoints are in the neighbourhood, and
        terminals are intersected with it. If `node_id` is not in the graph,
        a copy of the full graph with fallback metadata is returned so
        guidance can still be produced.

        Args:
            graph: Source graph.
            node_id: Root of the neighbourhood.

        Returns:
            The neighbourhood as a new graph. It keeps the parent's id, so it
            always satisfies the id length limit; its metadata records the
            parent graph, the root node and the hop count.
        """
        if node_id not in graph.nodes:
            logger.debug("neighborhood_fallback_full_graph", graph_id=graph.id, node_id=node_id)
            return ProceduralGraph(
                id=graph.id,
                nodes=dict(graph.nodes),
                edges=list(graph.edges),
                terminal_ids=set(graph.terminal_ids),
                metadata={
                    "parent_graph": graph.id,
                    "root_node": node_id,
                    "hops": self.hops,
                    "fallback": "full_graph",
                },
            )
        visited = self.reachable(graph, node_id)
        return ProceduralGraph(
            id=graph.id,
            nodes={key: node for key, node in graph.nodes.items() if key in visited},
            edges=[edge for edge in graph.edges if edge.src in visited and edge.dst in visited],
            terminal_ids=graph.terminal_ids & visited,
            metadata={"parent_graph": graph.id, "root_node": node_id, "hops": self.hops},
        )

    def reachable(self, graph: ProceduralGraph, node_id: str) -> set[str]:
        """Return the ids reachable from `node_id` within `hops` steps, itself included.

        Args:
            graph: Source graph.
            node_id: Start node.

        Returns:
            The visited node ids.
        """
        visited: set[str] = {node_id}
        frontier: set[str] = {node_id}
        for _ in range(self.hops):
            frontier = {
                edge.dst for edge in graph.edges if edge.src in frontier and edge.dst not in visited
            }
            if not frontier:
                break
            visited |= frontier
        return visited


__all__ = ["ActionMatcher", "NeighborhoodExtractor"]

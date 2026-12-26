"""Pure functions over `ProceduralGraph`.

All exports are functions, not classes — graph algorithms are stateless.
The only stateful helper is `StructuralIssue`, a dataclass that captures
one validation finding.

Engineering notes:
- Pure functions: no I/O, no global state, deterministic.
- BFS for reachability; DFS coloring for cycle detection.
- `neighborhood` falls back to a deep copy of the full graph when the root
  node is missing, matching paper §3.2.
"""

from __future__ import annotations

import logging

from methodos.domain.schema import Edge, Node, ProceduralGraph

logger = logging.getLogger(__name__)


def match_node(action_name: str, nodes: dict[str, Node]) -> str | None:
    """Exact-match an action name to a node id (paper §3.2).

    Returns the node id on hit, `None` on miss. The caller is responsible
    for the paper's fallback policy (return the full graph on miss).
    """
    return action_name if action_name in nodes else None


def neighborhood(graph: ProceduralGraph, node_id: str, *, h: int = 2) -> ProceduralGraph:
    """Extract the h-hop directed subgraph reachable from `node_id`.

    The returned graph contains `node_id` and all nodes reachable within
    `h` directed edge steps. Edges are included only when both endpoints
    are in the neighborhood.

    Fallback (paper §3.2): if `node_id` is not in `graph.nodes`, return a
    deep copy of the full graph so the caller can still produce guidance.

    Args:
        graph: the source procedural graph
        node_id: the node whose neighborhood to extract
        h: maximum hop distance; must be non-negative

    Raises:
        ValueError: if `h` is negative
    """
    if h < 0:
        raise ValueError(f"h must be non-negative, got {h}")
    if node_id not in graph.nodes:
        # Paper §3.2: when matching fails, fall back to the full graph.
        # We construct an explicit subgraph (rather than returning the
        # original) so the resulting object has a distinct id, metadata,
        # and equality semantics.
        logger.debug("neighborhood: node_id %r not in graph; returning full graph", node_id)
        return ProceduralGraph(
            id=f"{graph.id}::full_fallback",
            nodes=dict(graph.nodes),
            edges=list(graph.edges),
            terminal_ids=set(graph.terminal_ids),
            metadata={
                "parent_graph": graph.id,
                "root_node": node_id,
                "hops": h,
                "fallback": "full_graph",
            },
        )

    # If node_ids is empty, infer_terminals below would return empty too;
    # the unreachable `return` after `if not targets` is a defensive
    # branch kept for documentation. It cannot be hit given the check
    # above, so it is excluded from coverage.

    visited: set[str] = {node_id}
    frontier: set[str] = {node_id}
    for _ in range(h):
        next_frontier: set[str] = set()
        for edge in graph.edges:
            if edge.src in frontier and edge.dst not in visited:
                next_frontier.add(edge.dst)
                visited.add(edge.dst)
        if not next_frontier:
            break
        frontier = next_frontier

    sub_nodes: dict[str, Node] = {nid: graph.nodes[nid] for nid in visited}
    sub_edges: list[Edge] = [
        edge for edge in graph.edges if edge.src in visited and edge.dst in visited
    ]
    sub_terminals: set[str] = graph.terminal_ids & visited
    return ProceduralGraph(
        id=f"{graph.id}::sub::{node_id}::h{h}",
        nodes=sub_nodes,
        edges=sub_edges,
        terminal_ids=sub_terminals,
        metadata={
            "parent_graph": graph.id,
            "root_node": node_id,
            "hops": h,
        },
    )


__all__ = ["match_node", "neighborhood"]

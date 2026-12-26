"""Graph edit operations (paper §3.3) and their application to a graph.

Each edit is a Pydantic model whose `kind` field discriminates the `Edit`
union, so the persisted and wire JSON shape is one object per edit. Every
variant implements `apply`, which returns a new graph and leaves its input
untouched. `EditUpdateAttr` extends the paper's four operations with an
in-place attribute replacement (delete + add semantics).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Annotated, Literal

import structlog
from pydantic import BaseModel, ConfigDict, Field

from methodos.domain.schema import Attribute, Edge, Node, ProceduralGraph, Relation

logger = structlog.get_logger(__name__)


class GraphEdit(BaseModel, ABC):
    """Base class of every edit operation.

    Subclasses declare a literal `kind` and implement `apply`.
    """

    model_config = ConfigDict(extra="forbid")

    @abstractmethod
    def apply(self, graph: ProceduralGraph) -> ProceduralGraph:
        """Return a copy of `graph` with this edit applied.

        Args:
            graph: Graph to edit; it is not mutated.

        Returns:
            The edited graph.

        Raises:
            ValueError: If the edit does not fit `graph`.
        """


class EditAddNode(GraphEdit):
    """Insert a new node. Fails if the id already exists."""

    kind: Literal["add_node"] = "add_node"
    node: Node

    def apply(self, graph: ProceduralGraph) -> ProceduralGraph:
        """Return `graph` with `node` added.

        Args:
            graph: Graph to edit; it is not mutated.

        Returns:
            The edited graph.

        Raises:
            ValueError: If a node with the same id exists.
        """
        if self.node.id in graph.nodes:
            raise ValueError(f"node {self.node.id!r} already exists")
        return graph.model_copy(update={"nodes": {**graph.nodes, self.node.id: self.node}})


class EditDeleteNode(GraphEdit):
    """Remove a node and all incident edges."""

    kind: Literal["delete_node"] = "delete_node"
    node_id: str = Field(min_length=1, max_length=128)

    def apply(self, graph: ProceduralGraph) -> ProceduralGraph:
        """Return `graph` without `node_id`, its incident edges and terminal mark.

        Args:
            graph: Graph to edit; it is not mutated.

        Returns:
            The edited graph.

        Raises:
            ValueError: If the node does not exist.
        """
        if self.node_id not in graph.nodes:
            raise ValueError(f"cannot delete unknown node {self.node_id!r}")
        return graph.model_copy(
            update={
                "nodes": {key: node for key, node in graph.nodes.items() if key != self.node_id},
                "edges": [
                    edge
                    for edge in graph.edges
                    if edge.src != self.node_id and edge.dst != self.node_id
                ],
                "terminal_ids": graph.terminal_ids - {self.node_id},
            }
        )


class EditAddEdge(GraphEdit):
    """Insert a new edge. Fails if the exact triplet already exists."""

    kind: Literal["add_edge"] = "add_edge"
    edge: Edge

    def apply(self, graph: ProceduralGraph) -> ProceduralGraph:
        """Return `graph` with `edge` appended.

        Args:
            graph: Graph to edit; it is not mutated.

        Returns:
            The edited graph.

        Raises:
            ValueError: If an endpoint is unknown or the edge already exists.
        """
        if self.edge.src not in graph.nodes or self.edge.dst not in graph.nodes:
            raise ValueError(
                f"edge endpoints must reference existing nodes: "
                f"{self.edge.src!r} or {self.edge.dst!r} unknown"
            )
        if self.edge in graph.edges:
            raise ValueError(f"edge {self.edge.src}->{self.edge.dst} already exists")
        return graph.model_copy(update={"edges": [*graph.edges, self.edge]})


class EditDeleteEdge(GraphEdit):
    """Remove a matching (src, dst, relation) triplet."""

    kind: Literal["delete_edge"] = "delete_edge"
    src: str = Field(min_length=1, max_length=128)
    dst: str = Field(min_length=1, max_length=128)
    relation: Relation

    def matches(self, edge: Edge) -> bool:
        """Return whether `edge` has this edit's (src, dst, relation) triplet."""
        return edge.src == self.src and edge.dst == self.dst and edge.relation == self.relation

    def apply(self, graph: ProceduralGraph) -> ProceduralGraph:
        """Return `graph` without the matching edges.

        Args:
            graph: Graph to edit; it is not mutated.

        Returns:
            The edited graph.

        Raises:
            ValueError: If no edge matches.
        """
        remaining = [edge for edge in graph.edges if not self.matches(edge)]
        if len(remaining) == len(graph.edges):
            raise ValueError(
                f"no matching edge to delete: {self.src}->{self.dst} ({self.relation.value})"
            )
        return graph.model_copy(update={"edges": remaining})


class EditUpdateAttr(GraphEdit):
    """Replace the attribute on a matching (src, dst, relation) edge."""

    kind: Literal["update_attr"] = "update_attr"
    src: str = Field(min_length=1, max_length=128)
    dst: str = Field(min_length=1, max_length=128)
    relation: Relation
    attribute: Attribute

    def matches(self, edge: Edge) -> bool:
        """Return whether `edge` has this edit's (src, dst, relation) triplet."""
        return edge.src == self.src and edge.dst == self.dst and edge.relation == self.relation

    def apply(self, graph: ProceduralGraph) -> ProceduralGraph:
        """Return `graph` with the attribute of every matching edge replaced.

        Args:
            graph: Graph to edit; it is not mutated.

        Returns:
            The edited graph.

        Raises:
            ValueError: If no edge matches.
        """
        if not any(self.matches(edge) for edge in graph.edges):
            raise ValueError(
                f"no matching edge to update: {self.src}->{self.dst} ({self.relation.value})"
            )
        updated = [
            Edge(src=edge.src, dst=edge.dst, relation=edge.relation, attribute=self.attribute)
            if self.matches(edge)
            else edge
            for edge in graph.edges
        ]
        return graph.model_copy(update={"edges": updated})


Edit = Annotated[
    EditAddNode | EditDeleteNode | EditAddEdge | EditDeleteEdge | EditUpdateAttr,
    Field(discriminator="kind"),
]


class GraphEditor:
    """Applies a sequence of edits to a graph."""

    @staticmethod
    def apply(graph: ProceduralGraph, edits: Sequence[Edit]) -> ProceduralGraph:
        """Apply `edits` in order to a deep copy of `graph`.

        Args:
            graph: Graph to edit; it is not mutated.
            edits: Edits applied in order.

        Returns:
            The edited graph, or a deep copy of `graph` when `edits` is empty.

        Raises:
            ValueError: If any edit does not fit the graph it is applied to.
        """
        result = graph.model_copy(deep=True)
        for edit in edits:
            result = edit.apply(result)
            logger.debug("graph_edit_applied", graph_id=graph.id, kind=edit.kind)
        if edits:
            logger.info("graph_edits_applied", graph_id=graph.id, edit_count=len(edits))
        return result


__all__ = [
    "Edit",
    "EditAddEdge",
    "EditAddNode",
    "EditDeleteEdge",
    "EditDeleteNode",
    "EditUpdateAttr",
    "GraphEdit",
    "GraphEditor",
]

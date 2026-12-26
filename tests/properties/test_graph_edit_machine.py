"""Hypothesis state machine for `methodos.domain.edits`.

Random sequences of the five edit kinds are applied through `GraphEditor`
and checked after every step against a reference model made of plain sets
and lists. Every edit also round-trips through the `Edit` JSON adapter
before it is applied, and every step checks that cycle repair yields an
acyclic graph.
"""

from __future__ import annotations

from typing import ClassVar

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule
from pydantic import TypeAdapter

from methodos.domain.analysis import GraphAnalyzer
from methodos.domain.edits import (
    Edit,
    EditAddEdge,
    EditAddNode,
    EditDeleteEdge,
    EditDeleteNode,
    EditUpdateAttr,
    GraphEditor,
)
from methodos.domain.schema import Attribute, Edge, Node, ProceduralGraph, Relation

EdgeKey = tuple[str, str, Relation, Attribute]

NODE_IDS = st.sampled_from([f"n{index}" for index in range(5)])
RELATIONS = st.sampled_from(list(Relation))
ATTRIBUTES = st.sampled_from(
    [
        Attribute(guidance="go", pitfalls="none"),
        Attribute(condition="when ready", guidance="proceed", pitfalls="rushing"),
        Attribute(condition="on error", guidance="retry", pitfalls="looping"),
    ]
)


@settings(max_examples=150, stateful_step_count=30, deadline=None)
class GraphEditMachine(RuleBasedStateMachine):
    """Applies random single-edit batches and compares with a reference model.

    The model holds the node ids, the terminal ids and the edges as
    `(src, dst, relation, attribute)` tuples in insertion order (`EditAddEdge`
    rejects a repeated `(src, dst, relation)` triplet, so the list has none).
    """

    ADAPTER: ClassVar[TypeAdapter[Edit]] = TypeAdapter(Edit)

    def __init__(self) -> None:
        super().__init__()
        self.edges: list[EdgeKey] = [
            ("n0", "n1", Relation.LEADS_TO, Attribute(guidance="go", pitfalls="none")),
            (
                "n1",
                "n2",
                Relation.REQUIRES,
                Attribute(condition="on error", guidance="retry", pitfalls="looping"),
            ),
        ]
        self.nodes: set[str] = {"n0", "n1", "n2"}
        self.terminals: set[str] = {"n2"}
        self.graph = ProceduralGraph(
            id="machine",
            nodes={node_id: Node(id=node_id) for node_id in sorted(self.nodes)},
            edges=[
                Edge(src=src, dst=dst, relation=relation, attribute=attribute)
                for src, dst, relation, attribute in self.edges
            ],
            terminal_ids=set(self.terminals),
        )

    def submit(self, edit: Edit, *, valid: bool) -> None:
        """Round-trip `edit` through JSON, apply it and check failure atomicity.

        Args:
            edit: The edit to apply as a one-element batch.
            valid: Whether the reference model expects the edit to succeed.
        """
        restored = self.ADAPTER.validate_json(self.ADAPTER.dump_json(edit))
        assert restored == edit
        if valid:
            self.graph = GraphEditor.apply(self.graph, [restored])
            return
        before = self.graph.model_copy(deep=True)
        with pytest.raises(ValueError):
            GraphEditor.apply(self.graph, [restored])
        assert self.graph == before

    @rule(node_id=NODE_IDS)
    def add_node(self, node_id: str) -> None:
        valid = node_id not in self.nodes
        self.submit(EditAddNode(node=Node(id=node_id)), valid=valid)
        self.nodes.add(node_id)

    @rule(node_id=NODE_IDS)
    def delete_node(self, node_id: str) -> None:
        valid = node_id in self.nodes
        self.submit(EditDeleteNode(node_id=node_id), valid=valid)
        self.nodes.discard(node_id)
        self.terminals.discard(node_id)
        self.edges = [key for key in self.edges if node_id not in key[:2]]
        assert all(node_id not in (edge.src, edge.dst) for edge in self.graph.edges)

    @rule(src=NODE_IDS, dst=NODE_IDS, relation=RELATIONS, attribute=ATTRIBUTES)
    def add_edge(self, src: str, dst: str, relation: Relation, attribute: Attribute) -> None:
        if src == dst:
            return
        key = (src, dst, relation, attribute)
        valid = (
            src in self.nodes
            and dst in self.nodes
            and all(existing[:3] != key[:3] for existing in self.edges)
        )
        edge = Edge(src=src, dst=dst, relation=relation, attribute=attribute)
        self.submit(EditAddEdge(edge=edge), valid=valid)
        if valid:
            self.edges.append(key)

    @rule(src=NODE_IDS, dst=NODE_IDS)
    def delete_edge(self, src: str, dst: str) -> None:
        valid = any(key[:2] == (src, dst) for key in self.edges)
        self.submit(EditDeleteEdge(src=src, dst=dst), valid=valid)
        self.edges = [key for key in self.edges if key[:2] != (src, dst)]

    @rule(src=NODE_IDS, dst=NODE_IDS, relation=RELATIONS, attribute=ATTRIBUTES)
    def update_attr(self, src: str, dst: str, relation: Relation, attribute: Attribute) -> None:
        valid = any(key[:3] == (src, dst, relation) for key in self.edges)
        edit = EditUpdateAttr(src=src, dst=dst, relation=relation, attribute=attribute)
        self.submit(edit, valid=valid)
        self.edges = [
            (key[0], key[1], key[2], attribute) if key[:3] == (src, dst, relation) else key
            for key in self.edges
        ]

    @rule(data=st.data(), attribute=ATTRIBUTES)
    def update_existing_attr(self, data: st.DataObject, attribute: Attribute) -> None:
        if not self.edges:
            return
        src, dst, relation, _ = data.draw(st.sampled_from(self.edges))
        self.update_attr(src, dst, relation, attribute)

    @rule(data=st.data())
    def delete_existing_edge(self, data: st.DataObject) -> None:
        if not self.edges:
            return
        src, dst, _, _ = data.draw(st.sampled_from(self.edges))
        self.delete_edge(src, dst)

    @rule()
    def repair_cycles(self) -> None:
        repair = GraphAnalyzer(self.graph).repair_cycles()
        assert not GraphAnalyzer(repair.graph).has_cycle()
        assert len(repair.graph.edges) + len(repair.removed) == len(self.graph.edges)
        assert all(edge in self.graph.edges for edge in repair.removed)
        assert bool(repair.removed) == GraphAnalyzer(self.graph).has_cycle()

    @invariant()
    def matches_model(self) -> None:
        assert set(self.graph.nodes) == self.nodes
        assert self.graph.terminal_ids == self.terminals
        assert [
            (edge.src, edge.dst, edge.relation, edge.attribute) for edge in self.graph.edges
        ] == self.edges

    @invariant()
    def edges_reference_nodes(self) -> None:
        assert all(
            edge.src in self.graph.nodes and edge.dst in self.graph.nodes
            for edge in self.graph.edges
        )
        assert self.graph.terminal_ids <= set(self.graph.nodes)


TestGraphEditMachine = GraphEditMachine.TestCase

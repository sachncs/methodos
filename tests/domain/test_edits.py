"""Tests for `methodos.domain.edits`."""

from __future__ import annotations

from typing import ClassVar

import pytest
from hypothesis import given, settings
from pydantic import TypeAdapter, ValidationError

from methodos.domain.edits import (
    Edit,
    EditAddEdge,
    EditAddNode,
    EditDeleteEdge,
    EditDeleteNode,
    EditUpdateAttr,
    GraphEdit,
    GraphEditor,
)
from methodos.domain.schema import Attribute, Node, ProceduralGraph, Relation
from tests.domain.support import GraphFactory, GraphStrategies


class EditTestCase:
    """Shared base graph `a -> b` with terminal `b`."""

    @pytest.fixture
    def graph(self) -> ProceduralGraph:
        return GraphFactory.graph("ab", [("a", "b")], {"b"})


class TestGraphEditor(EditTestCase):
    """`GraphEditor.apply` across all five Edit variants."""

    def test_empty_returns_deep_copy(self, graph: ProceduralGraph) -> None:
        edited = GraphEditor.apply(graph, [])
        assert edited == graph
        assert edited is not graph
        assert edited.nodes is not graph.nodes

    def test_add_node(self, graph: ProceduralGraph) -> None:
        edited = GraphEditor.apply(graph, [EditAddNode(node=Node(id="c", description="new"))])
        assert "c" in edited.nodes
        assert graph == GraphFactory.graph("ab", [("a", "b")], {"b"})

    def test_add_node_duplicate_raises(self, graph: ProceduralGraph) -> None:
        with pytest.raises(ValueError, match="already exists"):
            GraphEditor.apply(graph, [EditAddNode(node=Node(id="a"))])

    def test_delete_node_removes_incident_edges(self, graph: ProceduralGraph) -> None:
        edited = GraphEditor.apply(graph, [EditDeleteNode(node_id="a")])
        assert "a" not in edited.nodes
        assert edited.edges == []
        assert edited.terminal_ids == {"b"}

    def test_delete_terminal_node_unmarks_it(self, graph: ProceduralGraph) -> None:
        edited = GraphEditor.apply(graph, [EditDeleteNode(node_id="b")])
        assert edited.terminal_ids == set()

    def test_delete_node_unknown_raises(self, graph: ProceduralGraph) -> None:
        with pytest.raises(ValueError, match="cannot delete unknown"):
            GraphEditor.apply(graph, [EditDeleteNode(node_id="missing")])

    def test_add_edge(self, graph: ProceduralGraph) -> None:
        edited = GraphEditor.apply(graph, [EditAddEdge(edge=GraphFactory.edge("b", "a"))])
        assert any(edge.src == "b" and edge.dst == "a" for edge in edited.edges)

    def test_add_edge_dangling_src_raises(self, graph: ProceduralGraph) -> None:
        with pytest.raises(ValueError, match="edge endpoints"):
            GraphEditor.apply(graph, [EditAddEdge(edge=GraphFactory.edge("missing", "a"))])

    def test_add_edge_dangling_dst_raises(self, graph: ProceduralGraph) -> None:
        with pytest.raises(ValueError, match="edge endpoints"):
            GraphEditor.apply(graph, [EditAddEdge(edge=GraphFactory.edge("a", "missing"))])

    def test_add_edge_duplicate_raises(self, graph: ProceduralGraph) -> None:
        with pytest.raises(ValueError, match="already exists"):
            GraphEditor.apply(graph, [EditAddEdge(edge=GraphFactory.edge("a", "b"))])

    def test_add_edge_duplicate_triplet_with_new_attribute_raises(
        self, graph: ProceduralGraph
    ) -> None:
        edge = GraphFactory.edge("a", "b").model_copy(
            update={"attribute": Attribute(guidance="other", pitfalls="other")}
        )
        with pytest.raises(ValueError, match="already exists"):
            GraphEditor.apply(graph, [EditAddEdge(edge=edge)])

    def test_add_edge_same_endpoints_new_relation(self, graph: ProceduralGraph) -> None:
        edge = GraphFactory.edge("a", "b", relation=Relation.REQUIRES)
        assert len(GraphEditor.apply(graph, [EditAddEdge(edge=edge)]).edges) == 2

    def test_delete_edge(self, graph: ProceduralGraph) -> None:
        edited = GraphEditor.apply(graph, [EditDeleteEdge(src="a", dst="b")])
        assert edited.edges == []

    def test_delete_edge_removes_every_relation(self, graph: ProceduralGraph) -> None:
        graph = EditAddEdge(edge=GraphFactory.edge("a", "b", relation=Relation.REQUIRES)).apply(
            graph
        )
        edited = GraphEditor.apply(graph, [EditDeleteEdge(src="a", dst="b")])
        assert edited.edges == []

    def test_delete_edge_keeps_reverse_direction(self, graph: ProceduralGraph) -> None:
        graph = EditAddEdge(edge=GraphFactory.edge("b", "a")).apply(graph)
        edited = GraphEditor.apply(graph, [EditDeleteEdge(src="a", dst="b")])
        assert edited.edges == [GraphFactory.edge("b", "a")]

    def test_delete_edge_no_match_raises(self, graph: ProceduralGraph) -> None:
        with pytest.raises(ValueError, match="no matching edge to delete"):
            GraphEditor.apply(graph, [EditDeleteEdge(src="b", dst="a")])

    def test_deletions_apply_before_additions(self, graph: ProceduralGraph) -> None:
        kept = GraphFactory.edge("a", "b", relation=Relation.REQUIRES)
        edited = GraphEditor.apply(
            graph, [EditAddEdge(edge=kept), EditDeleteEdge(src="a", dst="b")]
        )
        assert edited.edges == [kept]

    def test_node_deletion_precedes_re_addition(self, graph: ProceduralGraph) -> None:
        edited = GraphEditor.apply(
            graph,
            [EditAddNode(node=Node(id="a", description="fresh")), EditDeleteNode(node_id="a")],
        )
        assert edited.nodes["a"].description == "fresh"
        assert edited.edges == []

    def test_ordered_is_stable_by_phase(self) -> None:
        attribute = GraphFactory.attribute()
        edits: list[Edit] = [
            EditUpdateAttr(src="a", dst="b", relation=Relation.LEADS_TO, attribute=attribute),
            EditAddEdge(edge=GraphFactory.edge("c", "a")),
            EditAddNode(node=Node(id="c")),
            EditAddNode(node=Node(id="d")),
            EditDeleteNode(node_id="x"),
            EditDeleteEdge(src="a", dst="b"),
        ]
        ordered = GraphEditor.ordered(edits)
        assert [edit.kind for edit in ordered] == [
            "delete_edge",
            "delete_node",
            "add_node",
            "add_node",
            "add_edge",
            "update_attr",
        ]
        assert [edit.node.id for edit in ordered if isinstance(edit, EditAddNode)] == ["c", "d"]

    def test_update_attr(self, graph: ProceduralGraph) -> None:
        attribute = Attribute(condition="c2", guidance="g2", pitfalls="p2")
        edited = GraphEditor.apply(
            graph,
            [EditUpdateAttr(src="a", dst="b", relation=Relation.LEADS_TO, attribute=attribute)],
        )
        assert edited.edges[0].attribute == attribute
        assert graph.edges[0].attribute == GraphFactory.attribute()

    def test_update_attr_no_match_raises(self, graph: ProceduralGraph) -> None:
        with pytest.raises(ValueError, match="no matching edge to update"):
            GraphEditor.apply(
                graph,
                [
                    EditUpdateAttr(
                        src="a",
                        dst="b",
                        relation=Relation.REPLACES,
                        attribute=GraphFactory.attribute(),
                    )
                ],
            )

    def test_sequential_edits_applied_in_order(self, graph: ProceduralGraph) -> None:
        edited = GraphEditor.apply(
            graph,
            [EditAddNode(node=Node(id="c")), EditAddEdge(edge=GraphFactory.edge("c", "a"))],
        )
        assert "c" in edited.nodes
        assert any(edge.src == "c" for edge in edited.edges)

    @given(GraphStrategies.acyclic_chain())
    @settings(max_examples=20, deadline=None)
    def test_apply_empty_edits_idempotent(self, generated: ProceduralGraph) -> None:
        assert GraphEditor.apply(generated, []) == generated


class TestEditApply(EditTestCase):
    """`Edit.apply` per-variant polymorphism."""

    def test_every_variant_is_a_graph_edit(self) -> None:
        for variant in (EditAddNode, EditDeleteNode, EditAddEdge, EditDeleteEdge, EditUpdateAttr):
            assert issubclass(variant, GraphEdit)

    def test_base_class_is_abstract(self) -> None:
        with pytest.raises(TypeError):
            GraphEdit()  # type: ignore[abstract]

    def test_add_node(self, graph: ProceduralGraph) -> None:
        assert "c" in EditAddNode(node=Node(id="c")).apply(graph).nodes

    def test_delete_node(self, graph: ProceduralGraph) -> None:
        assert "a" not in EditDeleteNode(node_id="a").apply(graph).nodes

    def test_add_edge(self, graph: ProceduralGraph) -> None:
        edited = EditAddEdge(edge=GraphFactory.edge("b", "a")).apply(graph)
        assert any(edge.src == "b" for edge in edited.edges)

    def test_delete_edge(self, graph: ProceduralGraph) -> None:
        assert EditDeleteEdge(src="a", dst="b").apply(graph).edges == []

    def test_update_attr(self, graph: ProceduralGraph) -> None:
        attribute = Attribute(condition="x", guidance="y", pitfalls="z")
        edit = EditUpdateAttr(src="a", dst="b", relation=Relation.LEADS_TO, attribute=attribute)
        assert edit.apply(graph).edges[0].attribute == attribute

    def test_apply_does_not_mutate_input(self, graph: ProceduralGraph) -> None:
        EditDeleteNode(node_id="a").apply(graph)
        assert set(graph.nodes) == {"a", "b"}
        assert len(graph.edges) == 1


class TestEditUnion:
    """Edit discriminated union parsing via TypeAdapter."""

    adapter: ClassVar[TypeAdapter[Edit]] = TypeAdapter(Edit)

    def test_parse_add_node(self) -> None:
        raw = {"kind": "add_node", "node": {"id": "n1"}}
        parsed = self.adapter.validate_python(raw)
        assert isinstance(parsed, EditAddNode)
        assert parsed.node.id == "n1"

    def test_parse_delete_node(self) -> None:
        raw = {"kind": "delete_node", "node_id": "old"}
        parsed = self.adapter.validate_python(raw)
        assert isinstance(parsed, EditDeleteNode)
        assert parsed.node_id == "old"

    def test_parse_add_edge(self) -> None:
        raw = {
            "kind": "add_edge",
            "edge": {
                "src": "a",
                "dst": "b",
                "relation": "leads_to",
                "attribute": {"condition": "c", "guidance": "g", "pitfalls": "p"},
            },
        }
        parsed = self.adapter.validate_python(raw)
        assert isinstance(parsed, EditAddEdge)
        assert parsed.edge.src == "a"
        assert parsed.edge.relation is Relation.LEADS_TO

    def test_parse_delete_edge(self) -> None:
        raw = {"kind": "delete_edge", "src": "a", "dst": "b"}
        parsed = self.adapter.validate_python(raw)
        assert isinstance(parsed, EditDeleteEdge)
        assert (parsed.src, parsed.dst) == ("a", "b")

    def test_delete_edge_rejects_relation(self) -> None:
        with pytest.raises(ValidationError):
            self.adapter.validate_python(
                {"kind": "delete_edge", "src": "a", "dst": "b", "relation": "requires"}
            )

    def test_parse_update_attr(self) -> None:
        raw = {
            "kind": "update_attr",
            "src": "a",
            "dst": "b",
            "relation": "leads_to",
            "attribute": {"condition": "c2", "guidance": "g2", "pitfalls": "p2"},
        }
        parsed = self.adapter.validate_python(raw)
        assert isinstance(parsed, EditUpdateAttr)
        assert parsed.attribute.condition == "c2"

    def test_unknown_kind_rejected(self) -> None:
        with pytest.raises(ValidationError):
            self.adapter.validate_python({"kind": "add_node_with_cheese", "node": {"id": "x"}})

    def test_missing_kind_rejected(self) -> None:
        with pytest.raises(ValidationError):
            self.adapter.validate_python({"node": {"id": "x"}})

    def test_add_node_self_loop_rejected_via_inner_node_validator(self) -> None:
        # EditAddNode has its own Node which has id validation
        raw = {"kind": "add_node", "node": {"id": ".hidden"}}
        with pytest.raises(ValidationError):
            self.adapter.validate_python(raw)

    def test_add_node_extra_rejected(self) -> None:
        raw = {"kind": "add_node", "node": {"id": "n1", "extra": "x"}}
        with pytest.raises(ValidationError):
            self.adapter.validate_python(raw)

    def test_json_round_trip_keeps_wire_shape(self) -> None:
        raw = {"kind": "delete_edge", "src": "a", "dst": "b"}
        parsed = self.adapter.validate_python(raw)
        assert parsed.model_dump(mode="json") == raw

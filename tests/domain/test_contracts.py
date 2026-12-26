"""Exact-output contracts of `methodos.domain`: event payloads and messages.

These tests pin the structured-log payloads and issue messages of the
domain algorithms, so a change to any field is caught.
"""

from __future__ import annotations

import pytest
from structlog.testing import capture_logs

from methodos.domain.analysis import GraphAnalyzer, StructuralIssue
from methodos.domain.edits import (
    Edit,
    EditAddEdge,
    EditAddNode,
    EditDeleteNode,
    EditUpdateAttr,
    GraphEditor,
)
from methodos.domain.locality import NeighborhoodExtractor
from methodos.domain.schema import Attribute, Node, Relation
from tests.domain.support import GraphFactory


class TestGraphEditorEvents:
    """Payloads of the edit events."""

    def test_applied_payloads(self) -> None:
        graph = GraphFactory.graph("ab", [("a", "b")], {"b"})
        edits: list[Edit] = [
            EditAddEdge(edge=GraphFactory.edge("b", "c")),
            EditAddNode(node=Node(id="c")),
        ]
        with capture_logs() as logs:
            GraphEditor.apply(graph, edits)
        assert logs == [
            {
                "event": "graph_edit_applied",
                "log_level": "debug",
                "graph_id": "g",
                "kind": "add_node",
            },
            {
                "event": "graph_edit_applied",
                "log_level": "debug",
                "graph_id": "g",
                "kind": "add_edge",
            },
            {
                "event": "graph_edits_applied",
                "log_level": "info",
                "graph_id": "g",
                "edit_count": 2,
                "kinds": ["add_node", "add_edge"],
                "node_count": 3,
                "edge_count": 2,
            },
        ]

    def test_failed_payload(self) -> None:
        graph = GraphFactory.graph("a")
        with capture_logs() as logs, pytest.raises(ValueError):
            GraphEditor.apply(graph, [EditDeleteNode(node_id="zz")])
        assert logs == [
            {
                "event": "graph_edit_failed",
                "log_level": "info",
                "graph_id": "g",
                "kind": "delete_node",
                "reason": "cannot delete unknown node 'zz'",
            }
        ]

    def test_update_attr_leaves_other_edges_alone(self) -> None:
        graph = GraphFactory.graph("abc", [("a", "b"), ("b", "c")], {"c"})
        attribute = Attribute(guidance="new", pitfalls="new")
        edit = EditUpdateAttr(src="a", dst="b", relation=Relation.LEADS_TO, attribute=attribute)
        edited = GraphEditor.apply(graph, [edit])
        assert [edge.attribute for edge in edited.edges] == [attribute, GraphFactory.attribute()]


class TestAnalyzerContracts:
    """Reachability on cycles, issue messages and analysis events."""

    def test_unreachable_target_through_cycle_terminates(self) -> None:
        graph = GraphFactory.graph("abcd", [("a", "b"), ("b", "c"), ("c", "b")])
        assert GraphAnalyzer(graph).has_path_to("a", ["d"]) is False

    def test_cycle_issue_and_payload(self) -> None:
        graph = GraphFactory.graph("ab", [("a", "b"), ("b", "a")], {"a"}, graph_id="cyc")
        with capture_logs() as logs:
            issues = GraphAnalyzer(graph).validate()
        assert issues == [
            StructuralIssue(
                code="cycle_detected", message="graph contains a cycle and allow_cycles=False"
            )
        ]
        assert logs == [
            {
                "event": "graph_validation_failed",
                "log_level": "info",
                "graph_id": "cyc",
                "codes": ["cycle_detected"],
            }
        ]

    def test_repair_payload(self) -> None:
        graph = GraphFactory.graph("ab", [("a", "b"), ("b", "a")], graph_id="cyc")
        with capture_logs() as logs:
            GraphAnalyzer(graph).repair_cycles()
        assert logs == [
            {
                "event": "graph_cycle_repaired",
                "log_level": "info",
                "graph_id": "cyc",
                "removed": ["b->a (leads_to)"],
            }
        ]


class TestNeighborhoodFallback:
    """An unknown root yields the whole graph and a debug event."""

    def test_fallback_keeps_edges_terminals_and_logs(self) -> None:
        graph = GraphFactory.graph("ab", [("a", "b")], {"b"})
        with capture_logs() as logs:
            fallback = NeighborhoodExtractor(hops=1).extract(graph, "missing")
        assert fallback.edges == graph.edges
        assert fallback.terminal_ids == {"b"}
        assert logs == [
            {
                "event": "neighborhood_fallback_full_graph",
                "log_level": "debug",
                "graph_id": "g",
                "node_id": "missing",
            }
        ]

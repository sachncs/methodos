"""Tests for `methodos.domain.locality`."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from methodos.domain.locality import ActionMatcher, NeighborhoodExtractor
from methodos.domain.schema import Node, ProceduralGraph
from tests.domain.support import GraphFactory, GraphStrategies


class TestActionMatcher:
    """`ActionMatcher.match` exact-string matching."""

    def test_hit_returns_node_id(self) -> None:
        nodes = {"foo": Node(id="foo"), "bar": Node(id="bar")}
        assert ActionMatcher().match("foo", nodes) == "foo"

    def test_miss_returns_none(self) -> None:
        assert ActionMatcher().match("quux", {"foo": Node(id="foo")}) is None

    def test_empty_nodes_returns_none(self) -> None:
        assert ActionMatcher().match("foo", {}) is None


class TestNeighborhoodExtractor:
    """`NeighborhoodExtractor.extract` BFS extraction with fallback."""

    def test_zero_hops_returns_only_root(self) -> None:
        graph = GraphFactory.graph("ab", [("a", "b")], {"b"})
        sub = NeighborhoodExtractor(hops=0).extract(graph, "a")
        assert set(sub.nodes) == {"a"}
        assert sub.edges == []

    def test_one_hop_includes_root_and_neighbors(self) -> None:
        graph = GraphFactory.graph("abc", [("a", "b"), ("b", "c")], {"c"})
        sub = NeighborhoodExtractor(hops=1).extract(graph, "a")
        assert set(sub.nodes) == {"a", "b"}
        assert [edge.src for edge in sub.edges] == ["a"]

    def test_two_hops_default(self) -> None:
        graph = GraphFactory.graph("abcd", [("a", "b"), ("b", "c"), ("c", "d")], {"d"})
        sub = NeighborhoodExtractor().extract(graph, "a")
        assert set(sub.nodes) == {"a", "b", "c"}
        assert sub.id == "g"

    def test_bfs_does_not_revisit(self) -> None:
        graph = GraphFactory.graph("abc", [("a", "b"), ("a", "c"), ("b", "c")], {"c"})
        sub = NeighborhoodExtractor(hops=2).extract(graph, "a")
        assert set(sub.nodes) == {"a", "b", "c"}
        assert len(sub.edges) == 3

    def test_stops_early_on_leaf(self) -> None:
        graph = GraphFactory.graph("ab", [("a", "b")], {"b"})
        sub = NeighborhoodExtractor(hops=5).extract(graph, "a")
        assert set(sub.nodes) == {"a", "b"}

    def test_unknown_node_falls_back_to_full_graph(self) -> None:
        graph = GraphFactory.graph("ab", [("a", "b")], {"b"})
        sub = NeighborhoodExtractor(hops=2).extract(graph, "missing")
        assert set(sub.nodes) == {"a", "b"}
        assert sub.id == "g"
        assert sub.metadata == {
            "parent_graph": "g",
            "root_node": "missing",
            "hops": 2,
            "fallback": "full_graph",
        }

    def test_maximum_length_ids_fit_the_subgraph_id(self) -> None:
        graph_id, node_id = "g" * 128, "n" * 128
        graph = ProceduralGraph(id=graph_id, nodes={node_id: Node(id=node_id)})
        sub = NeighborhoodExtractor(hops=1).extract(graph, node_id)
        assert sub.id == graph_id
        assert sub.metadata == {"parent_graph": graph_id, "root_node": node_id, "hops": 1}

    def test_maximum_length_graph_id_fits_the_fallback_id(self) -> None:
        graph = GraphFactory.graph("a", terminals={"a"}, graph_id="g" * 128)
        assert NeighborhoodExtractor(hops=1).extract(graph, "missing").id == "g" * 128

    def test_nodes_follow_graph_insertion_order(self) -> None:
        leaves = [f"leaf{index}" for index in range(24)]
        graph = ProceduralGraph(
            id="g",
            nodes={node_id: Node(id=node_id) for node_id in ["hub", *leaves]},
            edges=[GraphFactory.edge("hub", leaf) for leaf in leaves],
        )
        sub = NeighborhoodExtractor(hops=1).extract(graph, "hub")
        assert list(sub.nodes) == ["hub", *leaves]

    def test_negative_hops_rejected(self) -> None:
        with pytest.raises(ValueError, match="hops must be non-negative"):
            NeighborhoodExtractor(hops=-1)

    def test_returns_typed_procedural_graph(self) -> None:
        sub = NeighborhoodExtractor(hops=0).extract(GraphFactory.graph("a", terminals={"a"}), "a")
        assert isinstance(sub, ProceduralGraph)
        assert sub.schema_version == 1

    def test_metadata_preserves_parent(self) -> None:
        graph = GraphFactory.graph("a", terminals={"a"}, graph_id="parent")
        sub = NeighborhoodExtractor(hops=0).extract(graph, "a")
        assert sub.metadata == {"parent_graph": "parent", "root_node": "a", "hops": 0}

    def test_terminals_intersected(self) -> None:
        graph = GraphFactory.graph("ab", [("a", "b")], {"a", "b"})
        assert NeighborhoodExtractor(hops=0).extract(graph, "b").terminal_ids == {"b"}

    @given(GraphStrategies.acyclic_chain(), GraphStrategies.node_ids())
    @settings(max_examples=20, deadline=None)
    def test_root_in_subgraph(self, generated: ProceduralGraph, root: str) -> None:
        sub = NeighborhoodExtractor(hops=3).extract(generated, root)
        assert root in sub.nodes or sub.metadata.get("fallback") == "full_graph"

    @given(GraphStrategies.directed_graph(), st.integers(min_value=0, max_value=4))
    @settings(max_examples=40, deadline=None)
    def test_zero_hop_neighborhood_contains_only_known_root(
        self, generated: ProceduralGraph, root_index: int
    ) -> None:
        root = f"n{root_index}"
        sub = NeighborhoodExtractor(hops=0).extract(generated, root)
        assert set(sub.nodes) == {root}
        assert sub.edges == []
        assert sub.terminal_ids <= {root}

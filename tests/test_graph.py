"""Tests for `methodos.domain` edits, analysis and locality."""

from __future__ import annotations

import dataclasses

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from methodos.domain.analysis import GraphAnalyzer, StructuralIssue
from methodos.domain.edits import (
    EditAddEdge,
    EditAddNode,
    EditDeleteEdge,
    EditDeleteNode,
    EditUpdateAttr,
    GraphEditor,
)
from methodos.domain.locality import ActionMatcher, NeighborhoodExtractor
from methodos.domain.schema import (
    Attribute,
    Edge,
    Node,
    ProceduralGraph,
    Relation,
)


def attr() -> Attribute:
    """Standard edge attribute for tests."""
    return Attribute(condition="c", guidance="g", pitfalls="p")


def edge(src: str, dst: str, *, relation: Relation = Relation.LEADS_TO) -> Edge:
    """Edge helper."""
    return Edge(src=src, dst=dst, relation=relation, attribute=attr())


class TestMatchNode:
    """`ActionMatcher` exact-string matching."""

    def test_hit_returns_node_id(self) -> None:
        nodes = {"foo": Node(id="foo"), "bar": Node(id="bar")}
        assert ActionMatcher().match("foo", nodes) == "foo"

    def test_miss_returns_none(self) -> None:
        nodes = {"foo": Node(id="foo")}
        assert ActionMatcher().match("quux", nodes) is None

    def test_empty_nodes_returns_none(self) -> None:
        assert ActionMatcher().match("foo", {}) is None

    def test_hit_on_empty_string_id_rejected_at_construction(self) -> None:
        # Node ids must be non-empty per Pydantic validation, so this
        # state cannot be constructed directly. Verify the contract.
        with pytest.raises(ValidationError):
            Node(id="")


class TestNeighborhood:
    """`neighborhood` BFS extraction with fallback."""

    def test_zero_hops_returns_only_root(self) -> None:
        g = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b")},
            edges=[edge("a", "b")],
            terminal_ids={"b"},
        )
        sub = NeighborhoodExtractor(hops=0).extract(g, "a")
        assert set(sub.nodes.keys()) == {"a"}
        assert sub.edges == []

    def test_one_hop_includes_root_and_neighbors(self) -> None:
        g = ProceduralGraph(
            id="g",
            nodes={
                "a": Node(id="a"),
                "b": Node(id="b"),
                "c": Node(id="c"),
            },
            edges=[edge("a", "b"), edge("b", "c")],
            terminal_ids={"c"},
        )
        sub = NeighborhoodExtractor(hops=1).extract(g, "a")
        assert set(sub.nodes.keys()) == {"a", "b"}
        assert [e.src for e in sub.edges] == ["a"]

    def test_two_hops_default(self) -> None:
        g = ProceduralGraph(
            id="g",
            nodes={
                "a": Node(id="a"),
                "b": Node(id="b"),
                "c": Node(id="c"),
                "d": Node(id="d"),
            },
            edges=[
                edge("a", "b"),
                edge("b", "c"),
                edge("c", "d"),
            ],
            terminal_ids={"d"},
        )
        sub = NeighborhoodExtractor(hops=2).extract(g, "a")
        assert set(sub.nodes.keys()) == {"a", "b", "c"}

    def test_bfs_does_not_revisit(self) -> None:
        g = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b"), "c": Node(id="c")},
            edges=[edge("a", "b"), edge("a", "c"), edge("b", "c")],
            terminal_ids={"c"},
        )
        sub = NeighborhoodExtractor(hops=2).extract(g, "a")
        assert set(sub.nodes.keys()) == {"a", "b", "c"}

    def test_unknown_node_falls_back_to_full_graph(self) -> None:
        g = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b")},
            edges=[edge("a", "b")],
            terminal_ids={"b"},
        )
        sub = NeighborhoodExtractor(hops=2).extract(g, "missing")
        assert set(sub.nodes.keys()) == {"a", "b"}
        assert sub.id == "g::full_fallback"
        assert sub.metadata["fallback"] == "full_graph"

    def test_negative_h_rejected(self) -> None:
        with pytest.raises(ValueError, match="hops must be non-negative"):
            NeighborhoodExtractor(hops=-1)

    def test_returns_typed_procedural_graph(self) -> None:
        g = ProceduralGraph(id="g", nodes={"a": Node(id="a")}, terminal_ids={"a"})
        sub = NeighborhoodExtractor(hops=0).extract(g, "a")
        assert isinstance(sub, ProceduralGraph)
        assert sub.schema_version == 1

    def test_metadata_preserves_parent(self) -> None:
        g = ProceduralGraph(id="parent", nodes={"a": Node(id="a")}, terminal_ids={"a"})
        sub = NeighborhoodExtractor(hops=0).extract(g, "a")
        assert sub.metadata["parent_graph"] == "parent"
        assert sub.metadata["root_node"] == "a"
        assert sub.metadata["hops"] == 0

    def test_terminals_intersected(self) -> None:
        g = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b")},
            edges=[edge("a", "b")],
            terminal_ids={"a", "b"},
        )
        sub = NeighborhoodExtractor(hops=0).extract(g, "b")
        # Only "b" is in the neighborhood; "a" should not appear in sub.terminal_ids
        assert sub.terminal_ids == {"b"}


class TestValidate:
    """`validate` structural checks."""

    def test_healthy_graph_no_issues(self) -> None:
        g = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b")},
            edges=[edge("a", "b")],
            terminal_ids={"b"},
        )
        assert GraphAnalyzer(g).validate() == []

    def test_empty_graph_no_issues(self) -> None:
        g = ProceduralGraph(id="g")
        assert GraphAnalyzer(g).validate() == []

    def test_unreachable_node_reported(self) -> None:
        g = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b"), "orphan": Node(id="orphan")},
            edges=[edge("a", "b")],
            terminal_ids={"b"},
        )
        issues = GraphAnalyzer(g).validate()
        codes = [i.code for i in issues]
        assert "unreachable_from_terminal" in codes
        orphan_issues = [i for i in issues if i.node_id == "orphan"]
        assert len(orphan_issues) == 1

    def test_cycle_detected_when_disallowed(self) -> None:
        g = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b")},
            edges=[edge("a", "b"), edge("b", "a")],
            terminal_ids={"a"},
        )
        issues = GraphAnalyzer(g).validate(allow_cycles=False)
        assert any(i.code == "cycle_detected" for i in issues)

    def test_cycle_allowed_when_allowed(self) -> None:
        g = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b")},
            edges=[edge("a", "b"), edge("b", "a")],
            terminal_ids={"a"},
        )
        issues = GraphAnalyzer(g).validate(allow_cycles=True)
        assert not any(i.code == "cycle_detected" for i in issues)

    def test_inferred_terminals_when_explicit_empty(self) -> None:
        # terminal_ids empty; leaves (nodes with no outgoing edges) are inferred.
        g = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b")},
            edges=[edge("a", "b")],
            terminal_ids=set(),
        )
        # b is the leaf → inferred terminal; a reaches b → no issues.
        assert GraphAnalyzer(g).validate() == []

    def test_no_terminals_no_edges_returns_empty(self) -> None:
        # Isolated nodes with no edges: no inferred terminals → return early.
        g = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b")},
            edges=[],
            terminal_ids=set(),
        )
        assert GraphAnalyzer(g).validate() == []


class TestHasPathTo:
    """`has_path_to` BFS reachability."""

    def test_src_is_target(self) -> None:
        g = ProceduralGraph(id="g", nodes={"a": Node(id="a")})
        assert GraphAnalyzer(g).has_path_to("a", {"a"})

    def test_direct_neighbor(self) -> None:
        g = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b")},
            edges=[edge("a", "b")],
        )
        assert GraphAnalyzer(g).has_path_to("a", {"b"})

    def test_indirect_path(self) -> None:
        g = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b"), "c": Node(id="c")},
            edges=[edge("a", "b"), edge("b", "c")],
        )
        assert GraphAnalyzer(g).has_path_to("a", {"c"})

    def test_no_path(self) -> None:
        g = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b"), "c": Node(id="c")},
            edges=[edge("a", "b")],
        )
        assert not GraphAnalyzer(g).has_path_to("c", {"a"})

    def test_unknown_src_returns_false(self) -> None:
        g = ProceduralGraph(id="g", nodes={"a": Node(id="a")})
        assert not GraphAnalyzer(g).has_path_to("missing", {"a"})

    def test_multi_target_first_hit(self) -> None:
        g = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b"), "c": Node(id="c")},
            edges=[edge("a", "b"), edge("b", "c")],
        )
        assert GraphAnalyzer(g).has_path_to("a", {"c", "b"})

    def test_handles_cycle(self) -> None:
        g = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b"), "c": Node(id="c")},
            edges=[edge("a", "b"), edge("b", "a"), edge("a", "c")],
        )
        assert GraphAnalyzer(g).has_path_to("a", {"c"})

    def test_skips_revisited_nodes(self) -> None:
        # Diamond: a -> b, a -> c, b -> d, c -> d. BFS revisits d via two paths.
        g = ProceduralGraph(
            id="g",
            nodes={
                "a": Node(id="a"),
                "b": Node(id="b"),
                "c": Node(id="c"),
                "d": Node(id="d"),
            },
            edges=[
                edge("a", "b"),
                edge("a", "c"),
                edge("b", "d"),
                edge("c", "d"),
            ],
        )
        assert GraphAnalyzer(g).has_path_to("a", {"d"})


class TestHasReachableTerminal:
    """`has_reachable_terminal` thin wrapper."""

    def test_true_when_terminal_reachable(self) -> None:
        g = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b")},
            edges=[edge("a", "b")],
            terminal_ids={"b"},
        )
        assert GraphAnalyzer(g).has_reachable_terminal("a") is True

    def test_false_when_no_terminal_declared(self) -> None:
        g = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a")},
            terminal_ids=set(),
        )
        assert GraphAnalyzer(g).has_reachable_terminal("a") is False

    def test_false_when_unknown_node(self) -> None:
        g = ProceduralGraph(id="g", nodes={"a": Node(id="a")}, terminal_ids={"a"})
        assert GraphAnalyzer(g).has_reachable_terminal("missing") is False


class TestGraphEditor:
    """`GraphEditor.apply` across all five Edit variants."""

    def base(self) -> ProceduralGraph:
        return ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b")},
            edges=[edge("a", "b")],
            terminal_ids={"b"},
        )

    def test_empty_returns_deep_copy(self) -> None:
        g = self.base()
        new_g = GraphEditor.apply(g, [])
        assert new_g == g
        assert new_g is not g
        assert new_g.nodes is not g.nodes

    def test_add_node(self) -> None:
        g = self.base()
        new_g = GraphEditor.apply(g, [EditAddNode(node=Node(id="c", description="new"))])
        assert "c" in new_g.nodes
        assert g == self.base()  # original untouched

    def test_add_node_duplicate_raises(self) -> None:
        g = self.base()
        with pytest.raises(ValueError, match="already exists"):
            GraphEditor.apply(g, [EditAddNode(node=Node(id="a"))])

    def test_delete_node_removes_incident_edges(self) -> None:
        g = self.base()
        new_g = GraphEditor.apply(g, [EditDeleteNode(node_id="a")])
        assert "a" not in new_g.nodes
        assert new_g.edges == []
        # b is still a terminal (it was declared as such); "a" is removed
        # from terminals (it was the non-terminal node).
        assert new_g.terminal_ids == {"b"}

    def test_delete_node_unknown_raises(self) -> None:
        g = self.base()
        with pytest.raises(ValueError, match="cannot delete unknown"):
            GraphEditor.apply(g, [EditDeleteNode(node_id="missing")])

    def test_addedge(self) -> None:
        g = self.base()
        new_g = GraphEditor.apply(g, [EditAddEdge(edge=edge("b", "a"))])
        assert any(e.src == "b" and e.dst == "a" for e in new_g.edges)

    def test_add_edge_dangling_src_raises(self) -> None:
        g = self.base()
        with pytest.raises(ValueError, match="edge endpoints"):
            GraphEditor.apply(g, [EditAddEdge(edge=edge("missing", "a"))])

    def test_add_edge_dangling_dst_raises(self) -> None:
        g = self.base()
        with pytest.raises(ValueError, match="edge endpoints"):
            GraphEditor.apply(g, [EditAddEdge(edge=edge("a", "missing"))])

    def test_add_edge_duplicate_raises(self) -> None:
        g = self.base()
        with pytest.raises(ValueError, match="already exists"):
            GraphEditor.apply(g, [EditAddEdge(edge=edge("a", "b"))])

    def test_deleteedge(self) -> None:
        g = self.base()
        new_g = GraphEditor.apply(
            g,
            [
                EditDeleteEdge(
                    src="a",
                    dst="b",
                    relation=Relation.LEADS_TO,
                )
            ],
        )
        assert new_g.edges == []

    def test_delete_edge_no_match_raises(self) -> None:
        g = self.base()
        with pytest.raises(ValueError, match="no matching edge to delete"):
            GraphEditor.apply(
                g,
                [
                    EditDeleteEdge(
                        src="a",
                        dst="b",
                        relation=Relation.REPLACES,
                    )
                ],
            )

    def test_update_attr(self) -> None:
        g = self.base()
        new_attr = Attribute(condition="c2", guidance="g2", pitfalls="p2")
        new_g = GraphEditor.apply(
            g,
            [
                EditUpdateAttr(
                    src="a",
                    dst="b",
                    relation=Relation.LEADS_TO,
                    attribute=new_attr,
                )
            ],
        )
        assert new_g.edges[0].attribute == new_attr

    def test_update_attr_no_match_raises(self) -> None:
        g = self.base()
        with pytest.raises(ValueError, match="no matching edge to update"):
            GraphEditor.apply(
                g,
                [
                    EditUpdateAttr(
                        src="a",
                        dst="b",
                        relation=Relation.REPLACES,
                        attribute=attr(),
                    )
                ],
            )

    def test_sequential_edits_applied_in_order(self) -> None:
        g = self.base()
        new_g = GraphEditor.apply(
            g,
            [
                EditAddNode(node=Node(id="c")),
                EditAddEdge(edge=edge("c", "a")),
            ],
        )
        assert "c" in new_g.nodes
        assert any(e.src == "c" for e in new_g.edges)


class TestEditApply:
    """`Edit.apply` per-variant polymorphism."""

    def base(self) -> ProceduralGraph:
        return ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b")},
            edges=[edge("a", "b")],
            terminal_ids={"b"},
        )

    def test_add_node(self) -> None:
        new_g = EditAddNode(node=Node(id="c")).apply(self.base())
        assert "c" in new_g.nodes

    def test_delete_node(self) -> None:
        new_g = EditDeleteNode(node_id="a").apply(self.base())
        assert "a" not in new_g.nodes

    def test_addedge(self) -> None:
        new_g = EditAddEdge(edge=edge("b", "a")).apply(self.base())
        assert any(e.src == "b" for e in new_g.edges)

    def test_deleteedge(self) -> None:
        new_g = EditDeleteEdge(src="a", dst="b", relation=Relation.LEADS_TO).apply(self.base())
        assert new_g.edges == []

    def test_update_attr(self) -> None:
        new_attr = Attribute(condition="x", guidance="y", pitfalls="z")
        new_g = EditUpdateAttr(
            src="a", dst="b", relation=Relation.LEADS_TO, attribute=new_attr
        ).apply(self.base())
        assert new_g.edges[0].attribute == new_attr


class TestAdjacency:
    """`adjacency` builds a directed adjacency map."""

    def test_empty(self) -> None:
        g = ProceduralGraph(id="g")
        assert GraphAnalyzer(g).adjacency() == {}

    def test_singleedge(self) -> None:
        g = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b")},
            edges=[edge("a", "b")],
        )
        adj = GraphAnalyzer(g).adjacency()
        assert adj == {"a": ["b"], "b": []}

    def test_multi_edges(self) -> None:
        g = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b"), "c": Node(id="c")},
            edges=[edge("a", "b"), edge("a", "c")],
        )
        adj = GraphAnalyzer(g).adjacency()
        assert sorted(adj["a"]) == ["b", "c"]


class TestInferTerminals:
    """`infer_terminals` returns nodes with zero outgoing edges."""

    def test_simple(self) -> None:
        g = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b")},
            edges=[edge("a", "b")],
        )
        assert GraphAnalyzer(g).infer_terminals() == {"b"}

    def test_two_leaves(self) -> None:
        g = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b"), "c": Node(id="c")},
            edges=[edge("a", "b"), edge("a", "c")],
        )
        assert GraphAnalyzer(g).infer_terminals() == {"b", "c"}

    def test_no_edges_all_terminal(self) -> None:
        g = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b")},
        )
        assert GraphAnalyzer(g).infer_terminals() == {"a", "b"}


class TestHasCycle:
    """`has_cycle` cycle detection via DFS coloring."""

    def test_acyclic_no_cycle(self) -> None:
        g = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b"), "c": Node(id="c")},
            edges=[edge("a", "b"), edge("b", "c")],
        )
        assert GraphAnalyzer(g).has_cycle() is False

    def test_direct_cycle(self) -> None:
        g = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b")},
            edges=[edge("a", "b"), edge("b", "a")],
        )
        assert GraphAnalyzer(g).has_cycle() is True

    def test_three_node_cycle(self) -> None:
        g = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b"), "c": Node(id="c")},
            edges=[edge("a", "b"), edge("b", "c"), edge("c", "a")],
        )
        assert GraphAnalyzer(g).has_cycle() is True

    def test_empty_no_cycle(self) -> None:
        g = ProceduralGraph(id="g")
        assert GraphAnalyzer(g).has_cycle() is False

    def test_isolated_node_no_cycle(self) -> None:
        g = ProceduralGraph(id="g", nodes={"a": Node(id="a")})
        assert GraphAnalyzer(g).has_cycle() is False


class TestStructuralIssue:
    """`StructuralIssue` dataclass equality and repr."""

    def test_repr_with_node_id(self) -> None:
        issue = StructuralIssue(code="x", message="y", node_id="z")
        assert "x" in repr(issue)
        assert "y" in repr(issue)
        assert "z" in repr(issue)

    def test_repr_without_node_id(self) -> None:
        issue = StructuralIssue(code="x", message="y")
        assert "x" in repr(issue)
        assert "y" in repr(issue)
        assert "node=" not in repr(issue)

    def test_equality(self) -> None:
        a = StructuralIssue(code="x", message="y", node_id="z")
        b = StructuralIssue(code="x", message="y", node_id="z")
        assert a == b

    def test_inequality(self) -> None:
        a = StructuralIssue(code="x", message="y")
        b = StructuralIssue(code="x", message="different")
        assert a != b

    def test_inequality_with_non_issue(self) -> None:
        issue: object = StructuralIssue(code="x", message="y")
        assert issue != "string"
        assert issue != 42
        assert issue is not None

    def test_is_frozen(self) -> None:
        issue = StructuralIssue(code="x", message="y")
        with pytest.raises(dataclasses.FrozenInstanceError):
            issue.code = "z"  # type: ignore[misc]


# ----------------------------------------------------------------------------
# Property-based tests (hypothesis)
# ----------------------------------------------------------------------------

# Strategy: build a small acyclic graph
node_id_st = st.text(
    alphabet=st.characters(whitelist_categories=["L", "N"], max_codepoint=0x7E),
    min_size=1,
    max_size=8,
).filter(lambda s: not s.startswith("."))


@st.composite
def small_acyclic_graph(draw: st.DrawFn) -> ProceduralGraph:
    """Generate a small acyclic graph with 1-5 nodes."""
    n = draw(st.integers(min_value=1, max_value=5))
    node_ids = draw(
        st.lists(
            node_id_st,
            min_size=n,
            max_size=n,
            unique=True,
        )
    )
    nodes = {nid: Node(id=nid) for nid in node_ids}
    edges: list[Edge] = []
    # Linear chain: node[0] -> node[1] -> node[2] -> ...
    for i in range(len(node_ids) - 1):
        edges.append(
            Edge(
                src=node_ids[i],
                dst=node_ids[i + 1],
                relation=Relation.LEADS_TO,
                attribute=Attribute(condition="c", guidance="g", pitfalls="p"),
            )
        )
    # last node is the terminal
    return ProceduralGraph(
        id="gen",
        nodes=nodes,
        edges=edges,
        terminal_ids={node_ids[-1]},
    )


@st.composite
def small_directed_graph(draw: st.DrawFn) -> ProceduralGraph:
    """Generate a small arbitrary directed graph, including cycles."""
    node_ids = [f"n{i}" for i in range(5)]
    pairs = draw(
        st.lists(
            st.tuples(st.integers(min_value=0, max_value=4), st.integers(min_value=0, max_value=4)),
            unique=True,
            max_size=12,
        ).filter(lambda values: all(src != dst for src, dst in values))
    )
    edges = [edge(node_ids[src], node_ids[dst]) for src, dst in pairs]
    terminal_indexes = draw(st.sets(st.integers(min_value=0, max_value=4), max_size=5))
    return ProceduralGraph(
        id="generated",
        nodes={node_id: Node(id=node_id) for node_id in node_ids},
        edges=edges,
        terminal_ids={node_ids[index] for index in terminal_indexes},
    )


class TestProperties:
    """Property-based invariants via hypothesis."""

    @given(small_acyclic_graph())
    @settings(max_examples=20, deadline=None)
    def test_acyclic_graph_has_no_cycle(self, g: ProceduralGraph) -> None:
        assert GraphAnalyzer(g).has_cycle() is False

    @given(small_acyclic_graph())
    @settings(max_examples=20, deadline=None)
    def test_first_node_reaches_terminal(self, g: ProceduralGraph) -> None:
        first = next(iter(g.nodes))
        terminal = next(iter(g.terminal_ids))
        assert GraphAnalyzer(g).has_path_to(first, {terminal})

    @given(small_acyclic_graph())
    @settings(max_examples=20, deadline=None)
    def test_validate_clean_on_acyclic(self, g: ProceduralGraph) -> None:
        assert GraphAnalyzer(g).validate() == []

    @given(small_acyclic_graph())
    @settings(max_examples=20, deadline=None)
    def test_apply_empty_edits_idempotent(self, g: ProceduralGraph) -> None:
        assert GraphEditor.apply(g, []) == g

    @given(small_acyclic_graph(), node_id_st)
    @settings(max_examples=20, deadline=None)
    def test_neighborhood_root_in_subgraph(self, g: ProceduralGraph, root: str) -> None:
        if root not in g.nodes:
            return
        sub = NeighborhoodExtractor(hops=3).extract(g, root)
        assert root in sub.nodes

    @given(small_directed_graph())
    @settings(max_examples=40, deadline=None)
    def test_adjacency_preserves_every_edge(self, g: ProceduralGraph) -> None:
        adjacency_map = GraphAnalyzer(g).adjacency()
        assert set(adjacency_map) == set(g.nodes)
        assert all(edge.dst in adjacency_map[edge.src] for edge in g.edges)

    @given(small_directed_graph(), st.integers(min_value=0, max_value=4))
    @settings(max_examples=40, deadline=None)
    def test_zero_hop_neighborhood_contains_only_known_root(
        self, g: ProceduralGraph, root_index: int
    ) -> None:
        root = f"n{root_index}"
        subgraph = NeighborhoodExtractor(hops=0).extract(g, root)
        assert set(subgraph.nodes) == {root}
        assert subgraph.edges == []
        assert subgraph.terminal_ids <= {root}

    @given(small_directed_graph())
    @settings(max_examples=40, deadline=None)
    def test_cycle_detection_matches_back_edge_reachability(self, g: ProceduralGraph) -> None:
        expected = any(GraphAnalyzer(g).has_path_to(edge.dst, {edge.src}) for edge in g.edges)
        assert GraphAnalyzer(g).has_cycle() is expected

"""Tests for `methodos.domain.analysis`."""

from __future__ import annotations

import dataclasses
from itertools import pairwise

import pytest
from hypothesis import given, settings

from methodos.domain.analysis import GraphAnalyzer, StructuralIssue
from methodos.domain.schema import Node, ProceduralGraph, Relation
from tests.domain.support import GraphFactory, GraphStrategies


class TestValidate:
    """`GraphAnalyzer.validate` structural checks."""

    def test_healthy_graph_no_issues(self) -> None:
        graph = GraphFactory.graph("ab", [("a", "b")], {"b"})
        assert GraphAnalyzer(graph).validate() == []

    def test_empty_graph_no_issues(self) -> None:
        assert GraphAnalyzer(ProceduralGraph(id="g")).validate() == []

    def test_unreachable_node_reported(self) -> None:
        graph = GraphFactory.graph("abo", [("a", "b")], {"b"})
        issues = GraphAnalyzer(graph).validate()
        assert issues == [
            StructuralIssue(
                code="unreachable_from_terminal",
                message="node 'o' cannot reach any terminal",
                node_id="o",
            )
        ]

    def test_cycle_detected_when_disallowed(self) -> None:
        graph = GraphFactory.graph("ab", [("a", "b"), ("b", "a")], {"a"})
        issues = GraphAnalyzer(graph).validate(allow_cycles=False)
        assert any(issue.code == "cycle_detected" for issue in issues)

    def test_cycle_allowed_when_allowed(self) -> None:
        graph = GraphFactory.graph("ab", [("a", "b"), ("b", "a")], {"a"})
        issues = GraphAnalyzer(graph).validate(allow_cycles=True)
        assert not any(issue.code == "cycle_detected" for issue in issues)

    def test_inferred_terminals_when_explicit_empty(self) -> None:
        graph = GraphFactory.graph("ab", [("a", "b")])
        assert GraphAnalyzer(graph).validate() == []

    def test_isolated_nodes_are_their_own_terminals(self) -> None:
        assert GraphAnalyzer(GraphFactory.graph("ab")).validate() == []

    @given(GraphStrategies.acyclic_chain())
    @settings(max_examples=20, deadline=None)
    def test_validate_clean_on_acyclic(self, generated: ProceduralGraph) -> None:
        assert GraphAnalyzer(generated).validate() == []


class TestHasPathTo:
    """`GraphAnalyzer.has_path_to` BFS reachability."""

    def test_src_is_target(self) -> None:
        assert GraphAnalyzer(GraphFactory.graph("a")).has_path_to("a", {"a"})

    def test_direct_neighbor(self) -> None:
        assert GraphAnalyzer(GraphFactory.graph("ab", [("a", "b")])).has_path_to("a", {"b"})

    def test_indirect_path(self) -> None:
        graph = GraphFactory.graph("abc", [("a", "b"), ("b", "c")])
        assert GraphAnalyzer(graph).has_path_to("a", {"c"})

    def test_no_path(self) -> None:
        graph = GraphFactory.graph("abc", [("a", "b")])
        assert not GraphAnalyzer(graph).has_path_to("c", {"a"})

    def test_unknown_src_returns_false(self) -> None:
        assert not GraphAnalyzer(GraphFactory.graph("a")).has_path_to("missing", {"a"})

    def test_multi_target_first_hit(self) -> None:
        graph = GraphFactory.graph("abc", [("a", "b"), ("b", "c")])
        assert GraphAnalyzer(graph).has_path_to("a", {"c", "b"})

    def test_handles_cycle(self) -> None:
        graph = GraphFactory.graph("abc", [("a", "b"), ("b", "a"), ("a", "c")])
        assert GraphAnalyzer(graph).has_path_to("a", {"c"})

    def test_skips_revisited_nodes(self) -> None:
        graph = GraphFactory.graph("abcd", [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")])
        assert GraphAnalyzer(graph).has_path_to("a", {"d"})

    def test_exhausts_without_target(self) -> None:
        graph = GraphFactory.graph("abcde", [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")])
        assert not GraphAnalyzer(graph).has_path_to("a", {"e"})

    @given(GraphStrategies.acyclic_chain())
    @settings(max_examples=20, deadline=None)
    def test_first_node_reaches_terminal(self, generated: ProceduralGraph) -> None:
        first = next(iter(generated.nodes))
        terminal = next(iter(generated.terminal_ids))
        assert GraphAnalyzer(generated).has_path_to(first, {terminal})


class TestHasReachableTerminal:
    """`GraphAnalyzer.has_reachable_terminal`."""

    def test_true_when_terminal_reachable(self) -> None:
        graph = GraphFactory.graph("ab", [("a", "b")], {"b"})
        assert GraphAnalyzer(graph).has_reachable_terminal("a") is True

    def test_false_when_no_terminal_declared(self) -> None:
        assert GraphAnalyzer(GraphFactory.graph("a")).has_reachable_terminal("a") is False

    def test_false_when_unknown_node(self) -> None:
        graph = GraphFactory.graph("a", terminals={"a"})
        assert GraphAnalyzer(graph).has_reachable_terminal("missing") is False


class TestAdjacency:
    """`GraphAnalyzer.adjacency` builds a directed adjacency map."""

    def test_empty(self) -> None:
        assert GraphAnalyzer(ProceduralGraph(id="g")).adjacency() == {}

    def test_single_edge(self) -> None:
        graph = GraphFactory.graph("ab", [("a", "b")])
        assert GraphAnalyzer(graph).adjacency() == {"a": ["b"], "b": []}

    def test_multi_edges(self) -> None:
        graph = GraphFactory.graph("abc", [("a", "b"), ("a", "c")])
        assert sorted(GraphAnalyzer(graph).adjacency()["a"]) == ["b", "c"]

    @given(GraphStrategies.directed_graph())
    @settings(max_examples=40, deadline=None)
    def test_adjacency_preserves_every_edge(self, generated: ProceduralGraph) -> None:
        adjacency = GraphAnalyzer(generated).adjacency()
        assert set(adjacency) == set(generated.nodes)
        assert all(edge.dst in adjacency[edge.src] for edge in generated.edges)


class TestInferTerminals:
    """`GraphAnalyzer.infer_terminals` returns nodes with zero outgoing edges."""

    def test_simple(self) -> None:
        graph = GraphFactory.graph("ab", [("a", "b")])
        assert GraphAnalyzer(graph).infer_terminals() == {"b"}

    def test_two_leaves(self) -> None:
        graph = GraphFactory.graph("abc", [("a", "b"), ("a", "c")])
        assert GraphAnalyzer(graph).infer_terminals() == {"b", "c"}

    def test_no_edges_all_terminal(self) -> None:
        assert GraphAnalyzer(GraphFactory.graph("ab")).infer_terminals() == {"a", "b"}


class TestHasCycle:
    """`GraphAnalyzer.has_cycle` via DFS coloring."""

    def test_acyclic_no_cycle(self) -> None:
        graph = GraphFactory.graph("abc", [("a", "b"), ("b", "c")])
        assert GraphAnalyzer(graph).has_cycle() is False

    def test_direct_cycle(self) -> None:
        graph = GraphFactory.graph("ab", [("a", "b"), ("b", "a")])
        assert GraphAnalyzer(graph).has_cycle() is True

    def test_three_node_cycle(self) -> None:
        graph = GraphFactory.graph("abc", [("a", "b"), ("b", "c"), ("c", "a")])
        assert GraphAnalyzer(graph).has_cycle() is True

    def test_empty_no_cycle(self) -> None:
        assert GraphAnalyzer(ProceduralGraph(id="g")).has_cycle() is False

    def test_isolated_node_no_cycle(self) -> None:
        assert GraphAnalyzer(GraphFactory.graph("a")).has_cycle() is False

    @given(GraphStrategies.acyclic_chain())
    @settings(max_examples=20, deadline=None)
    def test_acyclic_graph_has_no_cycle(self, generated: ProceduralGraph) -> None:
        assert GraphAnalyzer(generated).has_cycle() is False

    @given(GraphStrategies.directed_graph())
    @settings(max_examples=40, deadline=None)
    def test_cycle_detection_matches_back_edge_reachability(
        self, generated: ProceduralGraph
    ) -> None:
        analyzer = GraphAnalyzer(generated)
        expected = any(analyzer.has_path_to(edge.dst, {edge.src}) for edge in generated.edges)
        assert analyzer.has_cycle() is expected


class TestRepairCycles:
    """`GraphAnalyzer.repair_cycles` drops cycle-closing edges deterministically."""

    def test_acyclic_graph_is_unchanged(self) -> None:
        graph = GraphFactory.graph("abc", [("a", "b"), ("b", "c")], {"c"})
        repair = GraphAnalyzer(graph).repair_cycles()
        assert repair.graph == graph
        assert repair.removed == ()

    def test_removes_the_edge_closing_a_cycle(self) -> None:
        graph = GraphFactory.graph("abc", [("a", "b"), ("b", "c"), ("c", "a")], {"c"})
        repair = GraphAnalyzer(graph).repair_cycles()
        assert repair.removed == (GraphFactory.edge("c", "a"),)
        assert [(edge.src, edge.dst) for edge in repair.graph.edges] == [("a", "b"), ("b", "c")]

    def test_removes_every_relation_between_closing_endpoints(self) -> None:
        graph = GraphFactory.graph("ab", [("a", "b")], {"b"})
        graph = graph.model_copy(
            update={
                "edges": [
                    *graph.edges,
                    GraphFactory.edge("b", "a"),
                    GraphFactory.edge("b", "a", relation=Relation.REQUIRES),
                ]
            }
        )
        repair = GraphAnalyzer(graph).repair_cycles()
        assert len(repair.removed) == 2
        assert repair.graph.edges == [GraphFactory.edge("a", "b")]

    def test_choice_follows_node_order(self) -> None:
        graph = GraphFactory.graph("ba", [("a", "b"), ("b", "a")])
        assert GraphAnalyzer(graph).cycle_closing_pairs() == {("a", "b")}

    def test_does_not_mutate_input(self) -> None:
        graph = GraphFactory.graph("ab", [("a", "b"), ("b", "a")])
        GraphAnalyzer(graph).repair_cycles()
        assert len(graph.edges) == 2

    @given(GraphStrategies.directed_graph())
    @settings(max_examples=60, deadline=None)
    def test_repaired_graph_is_acyclic(self, generated: ProceduralGraph) -> None:
        repair = GraphAnalyzer(generated).repair_cycles()
        assert GraphAnalyzer(repair.graph).has_cycle() is False
        assert len(repair.graph.edges) + len(repair.removed) == len(generated.edges)
        assert bool(repair.removed) is GraphAnalyzer(generated).has_cycle()


class TestDeepGraphs:
    """Traversals handle paths far longer than the interpreter recursion limit."""

    LENGTH = 3000

    @classmethod
    def chain(cls, *, closed: bool) -> ProceduralGraph:
        """Build `n0 -> n1 -> ... -> n2999`, optionally closed back into `n0`."""
        ids = [f"n{index}" for index in range(cls.LENGTH)]
        pairs = list(pairwise(ids))
        if closed:
            pairs.append((ids[-1], ids[0]))
        return ProceduralGraph(
            id="g",
            nodes={node_id: Node(id=node_id) for node_id in ids},
            edges=[GraphFactory.edge(src, dst) for src, dst in pairs],
            terminal_ids={ids[-1]},
        )

    def test_has_cycle_on_long_open_chain(self) -> None:
        assert GraphAnalyzer(self.chain(closed=False)).has_cycle() is False

    def test_has_cycle_on_long_closed_chain(self) -> None:
        assert GraphAnalyzer(self.chain(closed=True)).has_cycle() is True

    def test_repair_cycles_on_long_closed_chain(self) -> None:
        repair = GraphAnalyzer(self.chain(closed=True)).repair_cycles()
        assert repair.removed == (GraphFactory.edge(f"n{self.LENGTH - 1}", "n0"),)

    def test_validate_on_long_closed_chain(self) -> None:
        issues = GraphAnalyzer(self.chain(closed=True)).validate(allow_cycles=False)
        assert [issue.code for issue in issues] == ["cycle_detected"]


class TestStructuralIssue:
    """`StructuralIssue` value semantics and repr."""

    def test_repr_with_node_id(self) -> None:
        text = repr(StructuralIssue(code="x", message="y", node_id="z"))
        assert text == "StructuralIssue[x]: y (node='z')"

    def test_repr_without_node_id(self) -> None:
        assert repr(StructuralIssue(code="x", message="y")) == "StructuralIssue[x]: y"

    def test_equality(self) -> None:
        first = StructuralIssue(code="x", message="y", node_id="z")
        assert first == StructuralIssue(code="x", message="y", node_id="z")

    def test_inequality(self) -> None:
        assert StructuralIssue(code="x", message="y") != StructuralIssue(
            code="x", message="different"
        )

    def test_inequality_with_non_issue(self) -> None:
        issue: object = StructuralIssue(code="x", message="y")
        assert issue != "string"
        assert issue != 42

    def test_is_frozen(self) -> None:
        issue = StructuralIssue(code="x", message="y")
        with pytest.raises(dataclasses.FrozenInstanceError):
            issue.code = "z"  # type: ignore[misc]

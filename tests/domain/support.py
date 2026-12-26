"""Graph builders and Hypothesis strategies shared by the domain tests."""

from __future__ import annotations

from itertools import pairwise

from hypothesis import strategies as st

from methodos.domain.schema import Attribute, Edge, Node, ProceduralGraph, Relation


class GraphFactory:
    """Builders for small hand-written graphs."""

    @staticmethod
    def attribute() -> Attribute:
        return Attribute(condition="c", guidance="g", pitfalls="p")

    @staticmethod
    def edge(src: str, dst: str, *, relation: Relation = Relation.LEADS_TO) -> Edge:
        return Edge(src=src, dst=dst, relation=relation, attribute=GraphFactory.attribute())

    @staticmethod
    def graph(
        node_ids: str,
        edges: list[tuple[str, str]] | None = None,
        terminals: set[str] | None = None,
        graph_id: str = "g",
    ) -> ProceduralGraph:
        """Build a graph from a string of one-letter node ids and `(src, dst)` pairs."""
        return ProceduralGraph(
            id=graph_id,
            nodes={node_id: Node(id=node_id) for node_id in node_ids},
            edges=[GraphFactory.edge(src, dst) for src, dst in edges or []],
            terminal_ids=terminals or set(),
        )


class GraphStrategies:
    """Hypothesis strategies for generated graphs."""

    @staticmethod
    def is_valid_node_id(value: str) -> bool:
        return not value.startswith(".")

    @staticmethod
    def has_no_self_loop(pairs: list[tuple[int, int]]) -> bool:
        return all(src != dst for src, dst in pairs)

    @staticmethod
    def node_ids() -> st.SearchStrategy[str]:
        return st.text(
            alphabet=st.characters(whitelist_categories=["L", "N"], max_codepoint=0x7E),
            min_size=1,
            max_size=8,
        ).filter(GraphStrategies.is_valid_node_id)

    @staticmethod
    @st.composite
    def acyclic_chain(draw: st.DrawFn) -> ProceduralGraph:
        """Generate a linear chain of 1-5 nodes whose last node is terminal."""
        count = draw(st.integers(min_value=1, max_value=5))
        node_ids = draw(
            st.lists(GraphStrategies.node_ids(), min_size=count, max_size=count, unique=True)
        )
        return ProceduralGraph(
            id="gen",
            nodes={node_id: Node(id=node_id) for node_id in node_ids},
            edges=[GraphFactory.edge(src, dst) for src, dst in pairwise(node_ids)],
            terminal_ids={node_ids[-1]},
        )

    @staticmethod
    @st.composite
    def directed_graph(draw: st.DrawFn) -> ProceduralGraph:
        """Generate an arbitrary directed graph over `n0..n4`, cycles included."""
        node_ids = [f"n{index}" for index in range(5)]
        index = st.integers(min_value=0, max_value=4)
        pairs = draw(
            st.lists(st.tuples(index, index), unique=True, max_size=12).filter(
                GraphStrategies.has_no_self_loop
            )
        )
        terminal_indexes = draw(st.sets(index, max_size=5))
        return ProceduralGraph(
            id="generated",
            nodes={node_id: Node(id=node_id) for node_id in node_ids},
            edges=[GraphFactory.edge(node_ids[src], node_ids[dst]) for src, dst in pairs],
            terminal_ids={node_ids[position] for position in terminal_indexes},
        )

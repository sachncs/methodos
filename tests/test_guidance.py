"""Tests for `methodos.guidance`."""

from __future__ import annotations

import pytest

from methodos.domain.schema import Attribute, Edge, Node, ProceduralGraph, Relation
from methodos.guidance import GuidanceGenerator, GuidancePrompt
from tests.conftest import ScriptedLLM


class GuidanceTestCase:
    """Shared graph fixture for guidance tests."""

    @pytest.fixture
    def graph(self) -> ProceduralGraph:
        return ProceduralGraph(
            id="g1",
            nodes={
                "start": Node(id="start", description="begin task"),
                "search": Node(id="search", description="search Wikipedia"),
                "answer": Node(id="answer", description="final answer"),
            },
            edges=[
                Edge(
                    src="start",
                    dst="search",
                    relation=Relation.LEADS_TO,
                    attribute=Attribute(
                        condition="need information",
                        guidance="call search with focused query",
                        pitfalls="don't search with full question",
                    ),
                ),
                Edge(
                    src="search",
                    dst="answer",
                    relation=Relation.LEADS_TO,
                    attribute=Attribute(
                        condition="have enough info",
                        guidance="synthesize a concise answer",
                        pitfalls="don't repeat observations",
                    ),
                ),
            ],
            terminal_ids={"answer"},
        )

    @staticmethod
    def steps(count: int) -> list[tuple[str, str]]:
        return [(f"a{index}", f"obs{index}") for index in range(count)]


class TestGuidancePromptGraphText(GuidanceTestCase):
    """`GuidancePrompt.graph_text` produces a stable, parseable serialization."""

    @staticmethod
    def render(graph: ProceduralGraph) -> str:
        return GuidancePrompt(graph=graph, query="q", trajectory=()).graph_text()

    def test_includes_header(self, graph: ProceduralGraph) -> None:
        text = self.render(graph)
        assert "# Subgraph: g1" in text
        assert "# Nodes (3):" in text
        assert "# Edges (2):" in text

    def test_includes_node_descriptions(self, graph: ProceduralGraph) -> None:
        text = self.render(graph)
        assert "begin task" in text
        assert "search Wikipedia" in text

    def test_includes_node_without_description(self) -> None:
        graph = ProceduralGraph(id="g", nodes={"a": Node(id="a")}, terminal_ids={"a"})
        assert "(no description)" in self.render(graph)

    def test_includes_edge_attributes(self, graph: ProceduralGraph) -> None:
        text = self.render(graph)
        assert "need information" in text
        assert "call search with focused query" in text
        assert "don't search with full question" in text

    def test_marks_unconditional_transition(self) -> None:
        graph = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b")},
            edges=[
                Edge(
                    src="a",
                    dst="b",
                    relation=Relation.LEADS_TO,
                    attribute=Attribute(condition=None, guidance="go", pitfalls="none"),
                )
            ],
        )
        assert "condition: (unconditional)" in self.render(graph)

    def test_includes_relation_token(self, graph: ProceduralGraph) -> None:
        assert "--leads_to-->" in self.render(graph)

    def test_empty_graph_renders(self) -> None:
        text = self.render(ProceduralGraph(id="empty"))
        assert "# Subgraph: empty" in text
        assert "# Nodes (0):" in text
        assert "# Edges (0):" in text


class TestGuidancePromptTrajectoryText(GuidanceTestCase):
    """`GuidancePrompt.trajectory_text` formats recent action/observation pairs."""

    @staticmethod
    def render(trajectory: list[tuple[str, str]], window: int) -> str:
        prompt = GuidancePrompt(
            graph=ProceduralGraph(id="g"), query="q", trajectory=tuple(trajectory), window=window
        )
        return prompt.trajectory_text()

    def test_empty_trajectory_returns_empty_marker(self) -> None:
        assert self.render([], window=3) == "(no prior actions)"

    def test_window_zero_returns_empty_marker(self) -> None:
        assert self.render([("a", "b"), ("c", "d")], window=0) == "(no prior actions)"

    def test_negative_window_raises(self) -> None:
        with pytest.raises(ValueError, match="window must be non-negative"):
            self.render([("a", "b")], window=-1)

    def test_includes_action_and_observation(self) -> None:
        out = self.render([("search", "found X")], window=1)
        assert "ACTION: search" in out
        assert "OBS:    found X" in out

    def test_truncates_to_window(self) -> None:
        out = self.render(self.steps(10), window=3)
        assert "ACTION: a7" in out
        assert "ACTION: a8" in out
        assert "ACTION: a9" in out
        assert "ACTION: a6" not in out


class TestGuidanceGenerator(GuidanceTestCase):
    """`GuidanceGenerator.generate` end-to-end with a scripted LLM."""

    @pytest.fixture
    def llm(self) -> ScriptedLLM:
        return ScriptedLLM(["guidance-text"])

    async def test_returns_llm_response(self, llm: ScriptedLLM, graph: ProceduralGraph) -> None:
        out = await GuidanceGenerator(llm=llm).generate(
            graph=graph, query="What is the capital of France?", trajectory=[]
        )
        assert out == "guidance-text"

    async def test_calls_llm_with_system_prompt(
        self, llm: ScriptedLLM, graph: ProceduralGraph
    ) -> None:
        await GuidanceGenerator(llm=llm).generate(graph=graph, query="q", trajectory=[])
        assert llm.calls[0]["system"] == GuidancePrompt.SYSTEM_PROMPT

    async def test_user_prompt_includes_query(
        self, llm: ScriptedLLM, graph: ProceduralGraph
    ) -> None:
        await GuidanceGenerator(llm=llm).generate(
            graph=graph, query="Tell me about Paris.", trajectory=[]
        )
        assert "Tell me about Paris." in llm.calls[0]["user"]

    async def test_user_prompt_includes_trajectory(
        self, llm: ScriptedLLM, graph: ProceduralGraph
    ) -> None:
        await GuidanceGenerator(llm=llm).generate(
            graph=graph, query="q", trajectory=[("search", "found Paris is the capital")]
        )
        assert "ACTION: search" in llm.calls[0]["user"]
        assert "OBS:    found Paris is the capital" in llm.calls[0]["user"]

    async def test_accepts_any_iterable_trajectory(
        self, llm: ScriptedLLM, graph: ProceduralGraph
    ) -> None:
        await GuidanceGenerator(llm=llm, window=5).generate(
            graph=graph, query="q", trajectory=iter([("a", "b"), ("c", "d")])
        )
        assert "ACTION: a" in llm.calls[0]["user"]
        assert "ACTION: c" in llm.calls[0]["user"]

    async def test_user_prompt_includes_graph(
        self, llm: ScriptedLLM, graph: ProceduralGraph
    ) -> None:
        await GuidanceGenerator(llm=llm).generate(graph=graph, query="q", trajectory=[])
        user_prompt = llm.calls[0]["user"]
        assert "# Subgraph: g1" in user_prompt
        assert "search Wikipedia" in user_prompt
        assert "leads_to" in user_prompt

    async def test_temperature_is_zero(self, llm: ScriptedLLM, graph: ProceduralGraph) -> None:
        await GuidanceGenerator(llm=llm).generate(graph=graph, query="q", trajectory=[])
        assert llm.calls[0]["temperature"] == 0.0

    async def test_default_window_is_three(self, llm: ScriptedLLM, graph: ProceduralGraph) -> None:
        await GuidanceGenerator(llm=llm).generate(graph=graph, query="q", trajectory=self.steps(5))
        user_prompt = llm.calls[0]["user"]
        assert "ACTION: a2" in user_prompt
        assert "ACTION: a3" in user_prompt
        assert "ACTION: a4" in user_prompt
        assert "ACTION: a1" not in user_prompt

    async def test_explicit_window_overrides_default(
        self, llm: ScriptedLLM, graph: ProceduralGraph
    ) -> None:
        await GuidanceGenerator(llm=llm, window=2).generate(
            graph=graph, query="q", trajectory=self.steps(5)
        )
        user_prompt = llm.calls[0]["user"]
        assert "ACTION: a3" in user_prompt
        assert "ACTION: a4" in user_prompt
        assert "ACTION: a2" not in user_prompt

    async def test_returns_string_even_on_empty_response(self, graph: ProceduralGraph) -> None:
        out = await GuidanceGenerator(llm=ScriptedLLM([""])).generate(
            graph=graph, query="q", trajectory=[]
        )
        assert out == ""

    async def test_no_json_schema_passed(self, llm: ScriptedLLM, graph: ProceduralGraph) -> None:
        await GuidanceGenerator(llm=llm).generate(graph=graph, query="q", trajectory=[])
        assert llm.calls[0]["json_schema"] is None

    async def test_budget_scope_forwarded_when_given(
        self, llm: ScriptedLLM, graph: ProceduralGraph
    ) -> None:
        await GuidanceGenerator(llm=llm).generate(
            graph=graph, query="q", trajectory=[], budget_scope="tenant:g1"
        )
        assert llm.calls[0]["budget_scope"] == "tenant:g1"


class TestGuidanceSystemPrompt:
    """The system prompt is part of the wire contract."""

    def test_prompt_is_substantive(self) -> None:
        prompt = GuidancePrompt.SYSTEM_PROMPT.lower()
        assert len(prompt) > 200
        assert "procedural subgraph" in prompt
        assert "trajectory" in prompt
        assert "never" in prompt

"""Tests for `methodos.evolution` (Algorithm 1 and its collaborators)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import MutableMapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

import pytest
from pydantic import BaseModel
from structlog.testing import capture_logs

from methodos.adapter import Solver
from methodos.domain.edits import EditAddEdge, EditAddNode, EditDeleteNode
from methodos.domain.schema import Attribute, Edge, Node, ProceduralGraph, Relation
from methodos.evolution import (
    AcceptanceGate,
    ActionExecutor,
    BinaryScorer,
    EvolutionEngine,
    MeanScoreGate,
    NullActionExecutor,
    PairedBootstrapGate,
    Refiner,
    RefinerResponseParser,
    Rejection,
    RejectionMemory,
    RolloutBatch,
    RolloutResult,
    RolloutRunner,
    RoundOutcome,
    StructuralCheck,
    TaskScorer,
    TraceTail,
    TrainingStrides,
)
from methodos.llm import LLMClient
from methodos.storage import SQLiteRepository, Task, Trajectory
from tests.conftest import (
    InMemoryRepository,
    SampleGraphs,
    ScriptedLLM,
    SequenceSolver,
    StaticSolver,
)


class RecordingActionExecutor:
    """Executor returning scripted observations and recording every action."""

    def __init__(self, observations: dict[str, str]) -> None:
        self.observations = observations
        self.actions: list[str] = []

    async def execute(self, action: str) -> str:
        self.actions.append(action)
        return self.observations.get(action, "")


class HangingActionExecutor:
    """Executor that blocks forever after signalling that it started."""

    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def execute(self, action: str) -> str:
        del action
        self.started.set()
        await asyncio.Event().wait()
        return ""


class StepCountScorer:
    """Scorer giving partial credit: 1 / number of steps taken."""

    async def score(self, task: Task, steps: Sequence[tuple[str, str]], success: bool) -> float:
        del task, success
        return 1.0 / max(1, len(steps))


class OutOfRangeScorer:
    """Scorer returning an invalid score."""

    async def score(self, task: Task, steps: Sequence[tuple[str, str]], success: bool) -> float:
        del task, steps, success
        return 1.5


class RejectAllGate:
    """Acceptance gate that rejects every candidate."""

    def accepts(self, *, candidate: RolloutBatch, incumbent: RolloutBatch) -> bool:
        del candidate, incumbent
        return False


class RefinerScriptLLM(LLMClient):
    """LLM that answers refiner prompts with a fixed reply and guidance with ''."""

    REFINER_MARKER = "Propose a JSON array of edits."

    def __init__(self, refiner_reply: str = "[]") -> None:
        self.refiner_reply = refiner_reply
        self.calls: list[str] = []

    async def complete(
        self,
        *,
        system: str,
        user: str,
        json_schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
        budget_scope: str | None = None,
    ) -> str:
        del system, json_schema, temperature, budget_scope
        self.calls.append(user)
        return self.refiner_reply if self.REFINER_MARKER in user else ""

    def refiner_calls(self) -> list[str]:
        return [call for call in self.calls if self.REFINER_MARKER in call]

    async def close(self) -> None:
        """Own nothing, so there is nothing to release."""


class FailingSecondRefinerLLM(RefinerScriptLLM):
    """Refiner LLM that answers the first refiner prompt and raises on the next."""

    async def complete(
        self,
        *,
        system: str,
        user: str,
        json_schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
        budget_scope: str | None = None,
    ) -> str:
        if self.REFINER_MARKER in user and self.refiner_calls():
            raise RuntimeError("provider down")
        return await super().complete(
            system=system,
            user=user,
            json_schema=json_schema,
            temperature=temperature,
            budget_scope=budget_scope,
        )


class EditPayloads:
    """Raw refiner edit payloads."""

    ATTRIBUTE: ClassVar[dict[str, str]] = {"condition": "c", "guidance": "g", "pitfalls": "p"}

    @classmethod
    def add_edge(cls, src: str, dst: str) -> dict[str, Any]:
        edge = {"src": src, "dst": dst, "relation": "leads_to", "attribute": cls.ATTRIBUTE}
        return {"kind": "add_edge", "edge": edge}

    @classmethod
    def verify_step(cls) -> str:
        """A valid proposal adding `verify -> answer`."""
        return json.dumps(
            [{"kind": "add_node", "node": {"id": "verify"}}, cls.add_edge("verify", "answer")]
        )

    @classmethod
    def verify_detour(cls) -> str:
        """A valid proposal routing `search -> verify -> answer`."""
        return json.dumps(
            [
                {"kind": "add_node", "node": {"id": "verify"}},
                cls.add_edge("search", "verify"),
                cls.add_edge("verify", "answer"),
            ]
        )

    @classmethod
    def duplicate_node(cls) -> str:
        """A structurally invalid proposal re-adding `search`."""
        return json.dumps([{"kind": "add_node", "node": {"id": "search"}}])


class TestRolloutResult:
    """`RolloutResult.score` and `RolloutBatch` aggregation."""

    @staticmethod
    def result(score: float, success: bool = True) -> RolloutResult:
        trajectory = Trajectory(task=Task(query="q"), steps=(), score=score)
        return RolloutResult(trajectory=trajectory, success=success)

    def test_score_is_the_trajectory_score(self) -> None:
        assert self.result(0.5).score == 0.5

    @pytest.mark.parametrize("score", [-0.1, 1.01, float("nan")])
    def test_rejects_scores_outside_unit_interval(self, score: float) -> None:
        with pytest.raises(ValueError, match=r"task score must be in \[0, 1\]"):
            self.result(score)

    def test_mean_score_empty(self) -> None:
        assert RolloutBatch(results=()).mean_score == 0.0

    def test_mean_score_mixed(self) -> None:
        batch = RolloutBatch(
            results=(self.result(1.0), self.result(0.0, success=False), self.result(1.0))
        )
        assert batch.mean_score == pytest.approx(2 / 3)
        assert batch.scores == [1.0, 0.0, 1.0]
        assert len(batch.trajectories) == 3

    def test_mean_score_fractional(self) -> None:
        batch = RolloutBatch(results=(self.result(0.25), self.result(0.5)))
        assert batch.mean_score == pytest.approx(0.375)


class TestScorers:
    """Task scorer strategies."""

    async def test_binary_scorer(self) -> None:
        scorer = BinaryScorer()
        assert await scorer.score(Task(query="q"), [], True) == 1.0
        assert await scorer.score(Task(query="q"), [], False) == 0.0

    def test_scorers_satisfy_protocol(self) -> None:
        assert isinstance(BinaryScorer(), TaskScorer)
        assert isinstance(StepCountScorer(), TaskScorer)


class TestActionExecutors:
    """Action executor strategies."""

    async def test_null_executor_returns_empty_string(self) -> None:
        assert await NullActionExecutor().execute("search") == ""

    def test_action_executor_is_runtime_polymorphic(self) -> None:
        assert isinstance(RecordingActionExecutor({}), ActionExecutor)
        assert isinstance(NullActionExecutor(), ActionExecutor)


class TestRolloutRunner:
    """`RolloutRunner` loop termination rules."""

    @staticmethod
    def runner(solver: Solver, executor: ActionExecutor, max_steps: int = 10) -> RolloutRunner:
        return RolloutRunner(
            solver=solver, llm=ScriptedLLM(), max_steps=max_steps, action_executor=executor
        )

    async def test_uses_injected_action_executor(self) -> None:
        executor = RecordingActionExecutor({"search": RolloutRunner.TERMINATE_SUCCESS})
        runner = self.runner(StaticSolver(action="search"), executor, max_steps=2)
        result = await runner.run(SampleGraphs.three_node(), Task(query="q"))
        assert result.success
        assert executor.actions == ["search"]

    async def test_cancellation_propagates_through_action_executor(self) -> None:
        executor = HangingActionExecutor()
        runner = self.runner(StaticSolver(action="search"), executor, max_steps=50)
        rollout = asyncio.create_task(runner.run(SampleGraphs.three_node(), Task(query="q")))
        await executor.started.wait()
        rollout.cancel()
        with pytest.raises(asyncio.CancelledError):
            await rollout

    async def test_max_steps_zero_does_nothing(self) -> None:
        runner = self.runner(StaticSolver(action="FINISH"), NullActionExecutor(), max_steps=0)
        result = await runner.run(SampleGraphs.three_node(), Task(query="q"))
        assert result.success is False
        assert result.trajectory.score == 0.0
        assert result.trajectory.steps == ()

    async def test_doom_loop_aborts(self) -> None:
        solver = SequenceSolver(actions=["search", "search", "FINISH"])
        result = await self.runner(solver, NullActionExecutor()).run(
            SampleGraphs.three_node(), Task(query="q")
        )
        assert result.success is False
        assert result.trajectory.steps == (("search", ""),)

    async def test_runs_until_max_steps_without_signal(self) -> None:
        solver = SequenceSolver(actions=["a", "b", "c"])
        result = await self.runner(solver, NullActionExecutor(), max_steps=3).run(
            SampleGraphs.three_node(), Task(query="q")
        )
        assert [action for action, _ in result.trajectory.steps] == ["a", "b", "c"]

    async def test_terminate_success_marker(self) -> None:
        executor = RecordingActionExecutor({"search": RolloutRunner.TERMINATE_SUCCESS})
        result = await self.runner(StaticSolver(action="search"), executor).run(
            SampleGraphs.three_node(), Task(query="q")
        )
        assert result.success is True
        assert result.trajectory.score == 1.0

    async def test_terminate_failure_marker(self) -> None:
        executor = RecordingActionExecutor({"search": RolloutRunner.TERMINATE_FAILURE})
        result = await self.runner(StaticSolver(action="search"), executor).run(
            SampleGraphs.three_node(), Task(query="q")
        )
        assert result.success is False
        assert result.trajectory.score == 0.0
        assert executor.actions == ["search"]

    async def test_run_all_keeps_task_order(self) -> None:
        executor = RecordingActionExecutor({"search": RolloutRunner.TERMINATE_SUCCESS})
        batch = await self.runner(StaticSolver(action="search"), executor).run_all(
            SampleGraphs.three_node(), [Task(query="first"), Task(query="second")]
        )
        assert [trace.task.query for trace in batch.trajectories] == ["first", "second"]
        assert batch.mean_score == 1.0

    async def test_fractional_scores_from_scorer(self) -> None:
        runner = RolloutRunner(
            solver=SequenceSolver(actions=["a", "b", "c", "d"]),
            llm=ScriptedLLM(),
            max_steps=4,
            scorer=StepCountScorer(),
        )
        result = await runner.run(SampleGraphs.three_node(), Task(query="q"))
        assert result.score == 0.25
        assert result.trajectory.score == 0.25
        assert result.success is False

    async def test_rejects_out_of_range_score(self) -> None:
        runner = RolloutRunner(
            solver=StaticSolver(action="a"),
            llm=ScriptedLLM(),
            max_steps=1,
            scorer=OutOfRangeScorer(),
        )
        with pytest.raises(ValueError, match="task score must be in"):
            await runner.run(SampleGraphs.three_node(), Task(query="q"))

    def test_terminal_markers_distinct(self) -> None:
        assert RolloutRunner.TERMINATE_SUCCESS != RolloutRunner.TERMINATE_FAILURE
        assert RolloutRunner.TERMINATE_SUCCESS.startswith("__methodos_")
        assert RolloutRunner.TERMINATE_FAILURE.startswith("__methodos_")


class TestTraceTail:
    """`TraceTail.render` keeps the end of the concatenated traces."""

    def test_empty_traces(self) -> None:
        assert TraceTail(max_tokens=100).render([]) == ""

    def test_under_budget_returns_all(self) -> None:
        trace = Trajectory(task=Task(query="q"), steps=(("a", "b"),), score=1.0)
        text = TraceTail(max_tokens=1000).render([trace])
        assert "Task: q" in text
        assert "A: a" in text
        assert "O: b" in text

    def test_over_budget_truncates_from_beginning(self) -> None:
        steps = tuple((f"a{index}", f"o{index}") for index in range(1000))
        trace = Trajectory(task=Task(query="q"), steps=steps, score=1.0)
        text = TraceTail(max_tokens=10).render([trace])
        assert "Task: q" not in text
        assert "a999" in text

    def test_zero_max_tokens_returns_empty(self) -> None:
        trace = Trajectory(task=Task(query="q"), steps=(("a", "b"),), score=1.0)
        assert TraceTail(max_tokens=0).render([trace]) == ""


class TestRefinerResponseParser:
    """`RefinerResponseParser.parse` converts replies into edits."""

    def test_strips_markdown_fences(self) -> None:
        raw = '```json\n[{"kind": "add_node", "node": {"id": "v"}}]\n```'
        assert len(RefinerResponseParser().parse(raw)) == 1

    def test_unterminated_fence_is_stripped(self) -> None:
        raw = '```json\n[{"kind": "delete_node", "node_id": "a"}]'
        assert [edit.kind for edit in RefinerResponseParser().parse(raw)] == ["delete_node"]

    def test_fence_without_newline_is_stripped(self) -> None:
        raw = '```[{"kind": "delete_node", "node_id": "a"}]```'
        assert [edit.kind for edit in RefinerResponseParser().parse(raw)] == ["delete_node"]

    def test_text_after_closing_fence_is_ignored(self) -> None:
        raw = '```json\n[{"kind": "delete_node", "node_id": "a"}]\n```\nDone.'
        assert [edit.kind for edit in RefinerResponseParser().parse(raw)] == ["delete_node"]

    def test_text_before_opening_fence_is_ignored(self) -> None:
        raw = 'Here are the edits:\n```JSON\n[{"kind": "delete_node", "node_id": "a"}]\n```'
        assert [edit.kind for edit in RefinerResponseParser().parse(raw)] == ["delete_node"]

    def test_unfenced_array_inside_prose_is_found(self) -> None:
        raw = 'Edits: [{"kind": "delete_node", "node_id": "a"}] as requested.'
        assert [edit.kind for edit in RefinerResponseParser().parse(raw)] == ["delete_node"]

    def test_invalid_json_returns_empty(self) -> None:
        assert RefinerResponseParser().parse("not json at all") == []

    def test_non_list_returns_empty(self) -> None:
        assert RefinerResponseParser().parse('{"not": "a list"}') == []

    def test_non_dict_items_are_skipped(self) -> None:
        raw = json.dumps([1, "x", {"kind": "delete_node", "node_id": "a"}])
        assert [edit.kind for edit in RefinerResponseParser().parse(raw)] == ["delete_node"]

    def test_malformed_edit_dropped(self) -> None:
        raw = json.dumps(
            [
                {"kind": "add_node", "node": {"id": "ok"}},
                {"kind": "add_node", "node": {"id": ".starts_with_dot"}},
            ]
        )
        edits = RefinerResponseParser().parse(raw)
        assert len(edits) == 1
        assert isinstance(edits[0], EditAddNode)
        assert edits[0].node.id == "ok"

    def test_unknown_kind_dropped(self) -> None:
        raw = json.dumps(
            [{"kind": "add_node", "node": {"id": "ok"}}, {"kind": "make_coffee", "intensity": 1}]
        )
        assert len(RefinerResponseParser().parse(raw)) == 1

    def test_every_edit_kind_parses(self) -> None:
        raw = json.dumps(
            [
                {"kind": "add_node", "node": {"id": "a"}},
                {"kind": "delete_node", "node_id": "a"},
                EditPayloads.add_edge("a", "b"),
                {"kind": "delete_edge", "src": "a", "dst": "b"},
                {
                    "kind": "update_attr",
                    "src": "a",
                    "dst": "b",
                    "relation": "replaces",
                    "attribute": EditPayloads.ATTRIBUTE,
                },
            ]
        )
        kinds = [edit.kind for edit in RefinerResponseParser().parse(raw)]
        assert kinds == ["add_node", "delete_node", "add_edge", "delete_edge", "update_attr"]


class TestRefiner:
    """`Refiner.propose` prompt construction and parsing."""

    async def test_parses_valid_json(self) -> None:
        llm = ScriptedLLM(responses=[EditPayloads.verify_step()])
        edits = await Refiner(llm=llm).propose(
            graph=SampleGraphs.three_node(), traces=[], rejected=[]
        )
        assert [edit.kind for edit in edits] == ["add_node", "add_edge"]
        assert isinstance(edits[0], EditAddNode)
        assert edits[0].node.id == "verify"

    async def test_invalid_reply_returns_empty(self) -> None:
        llm = ScriptedLLM(responses=["not json at all"])
        edits = await Refiner(llm=llm).propose(
            graph=SampleGraphs.three_node(), traces=[], rejected=[]
        )
        assert edits == []

    async def test_prompt_includes_graph_and_traces(self) -> None:
        llm = ScriptedLLM(responses=["[]"])
        trace = Trajectory(task=Task(query="Q"), steps=(("a", "b"),), score=1.0)
        await Refiner(llm=llm).propose(graph=SampleGraphs.three_node(), traces=[trace], rejected=[])
        user_prompt = llm.calls[0]["user"]
        assert "# Task: Q" in user_prompt
        assert "A: a" in user_prompt
        assert "O: b" in user_prompt
        assert "id=test" in user_prompt

    async def test_prompt_includes_rejection_history(self) -> None:
        llm = ScriptedLLM(responses=["[]"])
        rejected = [
            Rejection(
                edits=(EditAddNode(node=Node(id="rej")), EditDeleteNode(node_id="gone")),
                val_score=0.3,
            ),
            Rejection(
                edits=(EditAddNode(node=Node(id="loose")),),
                diagnostics=("unreachable_from_terminal: node 'loose' cannot reach any terminal",),
            ),
        ]
        await Refiner(llm=llm).propose(
            graph=SampleGraphs.three_node(), traces=[], rejected=rejected
        )
        user_prompt = llm.calls[0]["user"]
        assert "REJECTED (val_score=0.300)" in user_prompt
        assert '"node_id": "gone"' in user_prompt
        assert "REJECTED (structural: unreachable_from_terminal" in user_prompt
        assert '"id": "loose"' in user_prompt

    async def test_prompt_marks_empty_rejection_history(self) -> None:
        llm = ScriptedLLM(responses=["[]"])
        await Refiner(llm=llm).propose(graph=SampleGraphs.three_node(), traces=[], rejected=[])
        assert "(no rejected edits yet)" in llm.calls[0]["user"]

    async def test_system_prompt_and_temperature(self) -> None:
        llm = ScriptedLLM(responses=["[]"])
        await Refiner(llm=llm).propose(graph=SampleGraphs.three_node(), traces=[], rejected=[])
        assert llm.calls[0]["system"] == Refiner.SYSTEM_PROMPT
        assert llm.calls[0]["temperature"] == 0.0

    def test_prompt_mentions_required_keys(self) -> None:
        for token in ("JSON", "add_node", "add_edge", "leads_to", "attribute"):
            assert token in Refiner.SYSTEM_PROMPT


class TestStructuralCheck:
    """`StructuralCheck.prepare` builds and diagnoses candidates."""

    @pytest.fixture
    def attribute(self) -> Attribute:
        return Attribute(condition="c", guidance="g", pitfalls="p")

    def test_returns_new_graph_on_success(self, attribute: Attribute) -> None:
        graph = SampleGraphs.three_node()
        candidate = StructuralCheck().prepare(
            graph,
            [
                EditAddNode(node=Node(id="verify", description="verify answer")),
                EditAddEdge(
                    edge=Edge(
                        src="verify", dst="answer", relation=Relation.LEADS_TO, attribute=attribute
                    )
                ),
            ],
        )
        assert candidate.diagnostics == ()
        assert candidate.graph is not None
        assert "verify" in candidate.graph.nodes
        assert "verify" not in graph.nodes

    def test_returns_none_on_malformed_edit(self) -> None:
        candidate = StructuralCheck().prepare(
            SampleGraphs.three_node(), [EditAddNode(node=Node(id="search"))]
        )
        assert candidate.graph is None
        assert candidate.diagnostics == ("edit_failed: node 'search' already exists",)

    def test_repairs_introduced_cycle_when_disallowed(self, attribute: Attribute) -> None:
        cycle_edit = EditAddEdge(
            edge=Edge(src="answer", dst="start", relation=Relation.LEADS_TO, attribute=attribute)
        )
        candidate = StructuralCheck(allow_cycles=False).prepare(
            SampleGraphs.three_node(), [cycle_edit]
        )
        assert candidate.graph == SampleGraphs.three_node()
        assert candidate.diagnostics == ()

    def test_repair_can_leave_unreachable_nodes(self, attribute: Attribute) -> None:
        graph = ProceduralGraph(
            id="g",
            nodes={"s": Node(id="s"), "x": Node(id="x"), "t": Node(id="t")},
            edges=[
                Edge(src="s", dst="x", relation=Relation.LEADS_TO, attribute=attribute),
                Edge(src="s", dst="t", relation=Relation.LEADS_TO, attribute=attribute),
            ],
            terminal_ids={"t"},
        )
        back = EditAddEdge(
            edge=Edge(src="x", dst="s", relation=Relation.LEADS_TO, attribute=attribute)
        )
        candidate = StructuralCheck().prepare(graph, [back])
        assert candidate.graph is None
        assert candidate.diagnostics == (
            "unreachable_from_terminal: node 'x' cannot reach any terminal",
        )

    def test_keeps_cycles_when_allowed(self, attribute: Attribute) -> None:
        cycle_edit = EditAddEdge(
            edge=Edge(src="answer", dst="start", relation=Relation.LEADS_TO, attribute=attribute)
        )
        candidate = StructuralCheck(allow_cycles=True).prepare(
            SampleGraphs.three_node(), [cycle_edit]
        )
        assert candidate.graph is not None
        assert len(candidate.graph.edges) == 3

    def test_returns_none_on_unreachable_node(self) -> None:
        candidate = StructuralCheck().prepare(
            SampleGraphs.three_node(), [EditAddNode(node=Node(id="x"))]
        )
        assert candidate.graph is None
        assert candidate.diagnostics == (
            "unreachable_from_terminal: node 'x' cannot reach any terminal",
        )

    def test_allows_cycles_when_enabled(self, attribute: Attribute) -> None:
        graph = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b")},
            edges=[
                Edge(src="a", dst="b", relation=Relation.LEADS_TO, attribute=attribute),
                Edge(src="b", dst="a", relation=Relation.LEADS_TO, attribute=attribute),
            ],
            terminal_ids={"a", "b"},
        )
        candidate = StructuralCheck(allow_cycles=True).prepare(graph, [EditDeleteNode(node_id="a")])
        assert candidate.graph is not None


class TestMeanScoreGate:
    """The paper's `S_cand >= S_prev` rule."""

    @staticmethod
    def batch(*successes: bool) -> RolloutBatch:
        return RolloutBatch(
            results=tuple(
                RolloutResult(
                    trajectory=Trajectory(
                        task=Task(query="q"), steps=(), score=1.0 if success else 0.0
                    ),
                    success=success,
                )
                for success in successes
            )
        )

    def test_accepts_fractional_improvement(self) -> None:
        candidate = RolloutBatch(results=(TestRolloutResult.result(0.75),))
        incumbent = RolloutBatch(results=(TestRolloutResult.result(0.5),))
        assert MeanScoreGate().accepts(candidate=candidate, incumbent=incumbent)
        assert not MeanScoreGate().accepts(candidate=incumbent, incumbent=candidate)

    def test_accepts_equal_scores(self) -> None:
        assert MeanScoreGate().accepts(candidate=self.batch(True), incumbent=self.batch(True))

    def test_accepts_improvement(self) -> None:
        assert MeanScoreGate().accepts(candidate=self.batch(True), incumbent=self.batch(False))

    def test_rejects_regression(self) -> None:
        assert not MeanScoreGate().accepts(
            candidate=self.batch(True, False), incumbent=self.batch(True, True)
        )

    def test_satisfies_protocol(self) -> None:
        assert isinstance(MeanScoreGate(), AcceptanceGate)
        assert isinstance(RejectAllGate(), AcceptanceGate)


class TestPairedBootstrapGate:
    """The opt-in paired bootstrap rule."""

    @staticmethod
    def batch(*scores: float) -> RolloutBatch:
        return RolloutBatch(
            results=tuple(
                RolloutResult(
                    trajectory=Trajectory(task=Task(query=f"v{index}"), steps=(), score=score),
                    success=score == 1.0,
                )
                for index, score in enumerate(scores)
            )
        )

    def test_rejects_non_positive_resamples(self) -> None:
        with pytest.raises(ValueError, match="resamples must be positive"):
            PairedBootstrapGate(resamples=0)

    @pytest.mark.parametrize("confidence", [0.0, 1.0, -0.5, 1.5])
    def test_rejects_confidence_outside_unit_interval(self, confidence: float) -> None:
        with pytest.raises(ValueError, match="confidence must be in"):
            PairedBootstrapGate(confidence=confidence)

    def test_accepts_consistent_improvement(self) -> None:
        candidate = self.batch(*([1.0] * 20))
        incumbent = self.batch(*([1.0] * 10 + [0.0] * 10))
        assert PairedBootstrapGate().accepts(candidate=candidate, incumbent=incumbent)

    def test_rejects_tie(self) -> None:
        batch = self.batch(1.0, 0.0, 1.0, 0.0)
        assert not PairedBootstrapGate().accepts(candidate=batch, incumbent=batch)

    def test_rejects_improvement_below_margin(self) -> None:
        candidate = self.batch(*([1.0] * 20))
        incumbent = self.batch(*([1.0] * 18 + [0.0] * 2))
        gate = PairedBootstrapGate(min_improvement=0.5)
        assert not gate.accepts(candidate=candidate, incumbent=incumbent)

    def test_rejects_empty_batches(self) -> None:
        assert not PairedBootstrapGate().accepts(candidate=self.batch(), incumbent=self.batch())

    def test_requires_same_tasks(self) -> None:
        with pytest.raises(ValueError, match="same tasks"):
            PairedBootstrapGate().accepts(candidate=self.batch(1.0), incumbent=self.batch(1.0, 0.0))

    def test_decision_is_reproducible(self) -> None:
        gate = PairedBootstrapGate(resamples=50, seed=7)
        differences = [1.0, 0.0, -1.0, 1.0, 1.0]
        assert gate.lower_bound(differences) == gate.lower_bound(differences)

    def test_satisfies_protocol(self) -> None:
        assert isinstance(PairedBootstrapGate(), AcceptanceGate)


class TestRejectionMemory:
    """`RejectionMemory` bounded FIFO."""

    def test_construction_rejects_non_positive_max_size(self) -> None:
        with pytest.raises(ValueError, match="max_size must be positive"):
            RejectionMemory(max_size=0)
        with pytest.raises(ValueError, match="max_size must be positive"):
            RejectionMemory(max_size=-1)

    def test_empty_add_does_nothing(self) -> None:
        memory = RejectionMemory(max_size=10)
        memory.add(Rejection(edits=(), val_score=0.5))
        assert len(memory) == 0

    def test_records_every_edit_and_score(self) -> None:
        memory = RejectionMemory(max_size=10)
        edits = (EditAddNode(node=Node(id="x")), EditDeleteNode(node_id="y"))
        memory.add(Rejection(edits=edits, val_score=0.3))
        assert memory.snapshot() == [Rejection(edits=edits, val_score=0.3)]

    def test_records_structural_diagnostics(self) -> None:
        memory = RejectionMemory(max_size=10)
        rejection = Rejection(edits=(EditDeleteNode(node_id="y"),), diagnostics=("cycle",))
        memory.add(rejection)
        (stored,) = memory.snapshot()
        assert stored.val_score is None
        assert stored.diagnostics == ("cycle",)

    def test_evicts_oldest_at_capacity(self) -> None:
        memory = RejectionMemory(max_size=2)
        for node_id, score in (("a", 0.1), ("b", 0.2), ("c", 0.3)):
            memory.add(Rejection(edits=(EditAddNode(node=Node(id=node_id)),), val_score=score))
        assert [rejection.val_score for rejection in memory.snapshot()] == [0.2, 0.3]

    def test_snapshot_is_a_copy(self) -> None:
        memory = RejectionMemory(max_size=10)
        memory.add(Rejection(edits=(EditAddNode(node=Node(id="a")),), val_score=0.0))
        memory.snapshot().clear()
        assert len(memory) == 1


class TestRejection:
    """`Rejection.render` serializes rejections for the refiner."""

    def test_renders_score_and_all_edits(self) -> None:
        rejection = Rejection(
            edits=(EditAddNode(node=Node(id="a")), EditDeleteNode(node_id="b")), val_score=0.25
        )
        assert rejection.render() == (
            'REJECTED (val_score=0.250): [{"kind": "add_node", "node": {"id": "a", '
            '"description": ""}}, {"kind": "delete_node", "node_id": "b"}]'
        )

    def test_renders_structural_diagnostics(self) -> None:
        rejection = Rejection(edits=(EditDeleteNode(node_id="b"),), diagnostics=("x: 1", "y: 2"))
        assert rejection.render().startswith("REJECTED (structural: x: 1; y: 2): ")


class TestTrainingStrides:
    """Sequential stride selection of the training batch `B_k`."""

    TASKS: ClassVar[tuple[Task, ...]] = tuple(Task(query=f"t{index}") for index in range(5))

    @classmethod
    def queries(cls, strides: TrainingStrides, round_index: int) -> list[str]:
        return [task.query for task in strides.batch(round_index)]

    def test_whole_split_without_stride(self) -> None:
        strides = TrainingStrides(tasks=self.TASKS)
        assert (
            self.queries(strides, 1)
            == self.queries(strides, 4)
            == [
                "t0",
                "t1",
                "t2",
                "t3",
                "t4",
            ]
        )

    def test_consecutive_rounds_take_consecutive_strides(self) -> None:
        strides = TrainingStrides(tasks=self.TASKS, stride=2)
        assert self.queries(strides, 1) == ["t0", "t1"]
        assert self.queries(strides, 2) == ["t2", "t3"]

    def test_wraps_around_the_split(self) -> None:
        strides = TrainingStrides(tasks=self.TASKS, stride=2)
        assert self.queries(strides, 3) == ["t4", "t0"]
        assert self.queries(strides, 4) == ["t1", "t2"]

    def test_stride_larger_than_split_uses_whole_split(self) -> None:
        assert self.queries(TrainingStrides(tasks=self.TASKS[:2], stride=10), 2) == ["t0", "t1"]

    def test_empty_split_yields_empty_batches(self) -> None:
        assert TrainingStrides(tasks=(), stride=3).batch(1) == []

    def test_rejects_non_positive_stride(self) -> None:
        with pytest.raises(ValueError, match="stride must be positive"):
            TrainingStrides(tasks=self.TASKS, stride=0)


class TestEvolutionEngineConstruction:
    """`EvolutionEngine` argument validation and wiring."""

    @staticmethod
    def engine(**overrides: Any) -> EvolutionEngine:
        arguments: dict[str, Any] = {
            "llm": ScriptedLLM(),
            "repo": InMemoryRepository(),
            "train_tasks": [],
            "val_tasks": [],
            "solver": StaticSolver(),
        }
        return EvolutionEngine(**(arguments | overrides))

    def test_rejects_non_positive_k_rounds(self) -> None:
        with pytest.raises(ValueError, match="k_rounds must be positive"):
            self.engine(k_rounds=0)

    def test_rejects_non_positive_l_max(self) -> None:
        with pytest.raises(ValueError, match="l_max_tokens must be positive"):
            self.engine(l_max_tokens=0)

    def test_rejects_non_positive_max_steps(self) -> None:
        with pytest.raises(ValueError, match="max_steps must be positive"):
            self.engine(max_steps=0)

    def test_defaults_to_mean_score_gate(self) -> None:
        assert isinstance(self.engine().gate, MeanScoreGate)

    def test_accepts_opt_in_paired_bootstrap_gate(self) -> None:
        gate = PairedBootstrapGate(resamples=100)
        assert self.engine(gate=gate).gate is gate

    def test_engine_and_refiner_share_one_l_max_default(self) -> None:
        assert self.engine().refiner.context_tokens == Refiner.DEFAULT_L_MAX_TOKENS == 8000
        assert Refiner(llm=ScriptedLLM()).context_tokens == Refiner.DEFAULT_L_MAX_TOKENS

    def test_defaults_to_binary_scorer(self) -> None:
        assert isinstance(self.engine().runner.scorer, BinaryScorer)

    def test_wires_configuration_into_collaborators(self) -> None:
        scorer = StepCountScorer()
        engine = self.engine(l_max_tokens=123, max_steps=7, allow_cycles=True, scorer=scorer)
        assert engine.runner.scorer is scorer
        assert engine.refiner.context_tokens == 123
        assert engine.runner.max_steps == 7
        assert engine.structure.allow_cycles is True


class TestEvolutionEngineRun:
    """Algorithm 1 end to end with deterministic doubles."""

    @staticmethod
    def engine(
        llm: LLMClient,
        repo: InMemoryRepository | SQLiteRepository,
        k_rounds: int = 1,
        gate: AcceptanceGate | None = None,
    ) -> EvolutionEngine:
        return EvolutionEngine(
            llm=llm,
            repo=repo,
            train_tasks=[Task(query="t1"), Task(query="t2")],
            val_tasks=[Task(query="v1")],
            solver=StaticSolver(action="FINISH"),
            k_rounds=k_rounds,
            gate=gate,
        )

    @staticmethod
    async def seeded(repo: InMemoryRepository) -> ProceduralGraph:
        graph = SampleGraphs.three_node()
        await repo.save_graph(graph)
        return graph

    async def test_accepts_initial_when_no_edits(self) -> None:
        repo = InMemoryRepository()
        graph = await self.seeded(repo)
        result = await self.engine(RefinerScriptLLM("[]"), repo, k_rounds=3).run(graph)
        assert result.revision == graph.revision + 1
        assert result.model_copy(update={"revision": graph.revision}) == graph
        assert [event.outcome for event in repo.evolution_events] == ["accepted"] * 3

    async def test_accepts_valid_candidate_on_improvement(self) -> None:
        repo = InMemoryRepository()
        engine = self.engine(RefinerScriptLLM(EditPayloads.verify_step()), repo)
        result = await engine.run(await self.seeded(repo))
        assert "verify" in result.nodes

    async def test_rejects_structurally_invalid_candidate(self) -> None:
        repo = InMemoryRepository()
        engine = self.engine(RefinerScriptLLM(EditPayloads.duplicate_node()), repo)
        result = await engine.run(await self.seeded(repo))
        assert set(result.nodes) == {"start", "search", "answer"}
        (rejection,) = engine.rejection.snapshot()
        assert rejection.val_score is None
        assert rejection.diagnostics == ("edit_failed: node 'search' already exists",)
        event = repo.evolution_events[0]
        assert event.outcome == RoundOutcome.REJECTED_STRUCTURAL.value
        assert event.candidate_score is None
        assert event.edit_count == 1

    async def test_rejection_memory_included_in_next_prompt(self) -> None:
        llm = RefinerScriptLLM(EditPayloads.duplicate_node())
        repo = InMemoryRepository()
        await self.engine(llm, repo, k_rounds=2).run(await self.seeded(repo))
        refiner_calls = llm.refiner_calls()
        assert len(refiner_calls) == 2
        assert "REJECTED" not in refiner_calls[0]
        assert "REJECTED" in refiner_calls[1]

    async def test_rounds_draw_sequential_training_strides(self) -> None:
        llm = RefinerScriptLLM("[]")
        repo = InMemoryRepository()
        engine = EvolutionEngine(
            llm=llm,
            repo=repo,
            train_tasks=[Task(query="t1"), Task(query="t2"), Task(query="t3")],
            val_tasks=[Task(query="v1")],
            solver=StaticSolver(action="FINISH"),
            k_rounds=3,
            train_batch_size=2,
        )
        await engine.run(await self.seeded(repo))
        batches = [
            [query for query in ("t1", "t2", "t3") if f"# Task: {query} " in call]
            for call in llm.refiner_calls()
        ]
        assert batches == [["t1", "t2"], ["t1", "t3"], ["t2", "t3"]]

    async def test_persists_final_graph(self) -> None:
        repo = InMemoryRepository()
        result = await self.engine(RefinerScriptLLM("[]"), repo).run(await self.seeded(repo))
        loaded = await repo.load_graph(result.id)
        assert loaded.id == result.id
        assert len(repo.evolution_events) == 1
        assert repo.evolution_events[0].outcome == "accepted"

    async def test_persists_accepted_progress_when_a_later_round_raises(self) -> None:
        repo = InMemoryRepository()
        graph = await self.seeded(repo)
        engine = self.engine(FailingSecondRefinerLLM(EditPayloads.verify_step()), repo, k_rounds=3)
        with capture_logs() as logs, pytest.raises(RuntimeError, match="provider down"):
            await engine.run(graph)
        (aborted,) = [entry for entry in logs if entry["event"] == "evolution_aborted"]
        assert aborted["round_index"] == 2
        assert aborted["progress_saved"] is True
        saved = await repo.load_graph(graph.id)
        assert "verify" in saved.nodes
        assert saved.revision == graph.revision + 1

    async def test_failed_run_without_accepted_change_saves_nothing(self) -> None:
        repo = InMemoryRepository()
        graph = await self.seeded(repo)
        engine = self.engine(
            FailingSecondRefinerLLM(EditPayloads.duplicate_node()), repo, k_rounds=2
        )
        with pytest.raises(RuntimeError, match="provider down"):
            await engine.run(graph)
        assert await repo.load_graph(graph.id) == graph

    async def test_persists_versioned_graph_with_compare_and_swap(self, tmp_path: Path) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "evolution.db")
        graph = SampleGraphs.three_node()
        await repo.save_graph(graph)
        result = await self.engine(RefinerScriptLLM("[]"), repo).run(graph)
        assert result.revision == 1
        assert (await repo.load_graph(graph.id)).revision == 1

    async def test_persists_rejected_score_event(self) -> None:
        repo = InMemoryRepository()
        engine = self.engine(
            RefinerScriptLLM(EditPayloads.verify_detour()), repo, gate=RejectAllGate()
        )
        result = await engine.run(await self.seeded(repo))
        assert "verify" not in result.nodes
        assert repo.evolution_events[0].outcome == "rejected_score"
        assert repo.evolution_events[0].candidate_score == 0.0
        (rejection,) = engine.rejection.snapshot()
        assert rejection.val_score == 0.0
        assert [edit.kind for edit in rejection.edits] == ["add_node", "add_edge", "add_edge"]


class TestEvolutionEvents:
    """Every state change of Algorithm 1 emits a structured event."""

    @staticmethod
    def events(logs: list[MutableMapping[str, Any]], name: str) -> list[MutableMapping[str, Any]]:
        return [entry for entry in logs if entry["event"] == name]

    async def run(
        self, reply: str, gate: AcceptanceGate | None = None
    ) -> list[MutableMapping[str, Any]]:
        repo = InMemoryRepository()
        graph = SampleGraphs.three_node()
        await repo.save_graph(graph)
        engine = TestEvolutionEngineRun.engine(RefinerScriptLLM(reply), repo, gate=gate)
        with capture_logs() as logs:
            await engine.run(graph)
        return logs

    async def test_accepted_round_events(self) -> None:
        logs = await self.run(EditPayloads.verify_step())
        names = [entry["event"] for entry in logs]
        for name in (
            "evolution_started",
            "evolution_round_started",
            "rollout_batch_completed",
            "refiner_edits_proposed",
            "graph_edits_applied",
            "evolution_round_accepted",
            "evolution_finished",
            "evolved_graph_saved",
        ):
            assert name in names
        (accepted,) = self.events(logs, "evolution_round_accepted")
        assert accepted["graph_id"] == "test"
        assert accepted["round_index"] == 1
        assert accepted["current_score"] == 0.0
        assert accepted["candidate_score"] == 0.0
        assert accepted["edit_kinds"] == ["add_node", "add_edge"]

    async def test_structural_rejection_event_carries_diagnostics(self) -> None:
        logs = await self.run(EditPayloads.duplicate_node())
        (rejected,) = self.events(logs, "evolution_round_rejected")
        assert rejected["outcome"] == "rejected_structural"
        assert rejected["candidate_score"] is None
        assert rejected["diagnostics"] == ["edit_failed: node 'search' already exists"]
        assert self.events(logs, "graph_edit_failed")[0]["kind"] == "add_node"

    async def test_score_rejection_event(self) -> None:
        logs = await self.run(EditPayloads.verify_detour(), gate=RejectAllGate())
        (rejected,) = self.events(logs, "evolution_round_rejected")
        assert rejected["outcome"] == "rejected_score"
        assert rejected["candidate_score"] == 0.0
        assert self.events(logs, "rejection_recorded")[0]["edit_count"] == 3

    def test_cycle_repair_event(self) -> None:
        attribute = Attribute(condition="c", guidance="g", pitfalls="p")
        edit = EditAddEdge(
            edge=Edge(src="answer", dst="start", relation=Relation.LEADS_TO, attribute=attribute)
        )
        with capture_logs() as logs:
            StructuralCheck().prepare(SampleGraphs.three_node(), [edit])
        (repaired,) = self.events(logs, "graph_cycle_repaired")
        assert repaired["removed"] == ["answer->start (leads_to)"]

    def test_gate_decision_events(self) -> None:
        batch = TestMeanScoreGate.batch(True)
        with capture_logs() as logs:
            MeanScoreGate().accepts(candidate=batch, incumbent=batch)
            PairedBootstrapGate(resamples=10).accepts(candidate=batch, incumbent=batch)
            PairedBootstrapGate().accepts(
                candidate=RolloutBatch(results=()), incumbent=RolloutBatch(results=())
            )
        assert self.events(logs, "mean_score_gate_decided")[0]["accepted"] is True
        paired = self.events(logs, "paired_bootstrap_gate_decided")
        assert [entry["task_count"] for entry in paired] == [1, 0]

    def test_rejection_memory_events(self) -> None:
        memory = RejectionMemory(max_size=1)
        edits = (EditAddNode(node=Node(id="a")),)
        with capture_logs() as logs:
            memory.add(Rejection(edits=()))
            memory.add(Rejection(edits=edits, val_score=0.1))
            memory.add(Rejection(edits=edits, val_score=0.2))
        names = [entry["event"] for entry in logs]
        assert names == [
            "rejection_skipped_empty",
            "rejection_recorded",
            "rejection_evicted",
            "rejection_recorded",
        ]

"""Tests for `methodos.evolution` (Algorithm 1, EvolutionEngine, helpers)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import BaseModel

from methodos.adapter import Solver
from methodos.domain.edits import EditAddEdge, EditAddNode, EditDeleteNode
from methodos.domain.schema import Attribute, Edge, Node, ProceduralGraph, Relation
from methodos.evolution.engine import EvolutionEngine
from methodos.evolution.gate import AcceptanceGate, MeanScoreGate, StructuralCheck
from methodos.evolution.memory import RejectionMemory
from methodos.evolution.refiner import Refiner, RefinerResponseParser, TraceTail
from methodos.evolution.rollout import (
    ActionExecutor,
    NullActionExecutor,
    RolloutBatch,
    RolloutResult,
    RolloutRunner,
)
from methodos.llm import LLMClient
from methodos.storage import SQLiteRepository, Task, Trajectory
from tests.conftest import (
    InMemoryRepository,
    ScriptedLLM,
    SequenceSolver,
    StaticSolver,
    make_sample_graph,
)

# ----------------------------------------------------------------------------
# TraceTail
# ----------------------------------------------------------------------------


class TestTraceTail:
    def test_empty_traces(self) -> None:
        assert TraceTail(max_tokens=100).render([]) == ""

    def test_under_budget_returns_all(self) -> None:
        t = Trajectory(task=Task(query="q"), steps=(("a", "b"),), score=1.0)
        text = TraceTail(max_tokens=1000).render([t])
        assert "Task: q" in text
        assert "A: a" in text
        assert "O: b" in text

    def test_over_budget_truncates_from_beginning(self) -> None:
        # Build a long trajectory.
        steps = tuple((f"a{i}", f"o{i}") for i in range(1000))
        t = Trajectory(task=Task(query="q"), steps=steps, score=1.0)
        text = TraceTail(max_tokens=10).render([t])  # char_budget = 40
        assert "Task: q" not in text  # truncated from beginning
        # Last step should be preserved
        assert "a999" in text

    def test_zero_max_tokens_returns_empty(self) -> None:
        t = Trajectory(task=Task(query="q"), steps=(("a", "b"),), score=1.0)
        assert TraceTail(max_tokens=0).render([t]) == ""


# ----------------------------------------------------------------------------
# Rollouts
# ----------------------------------------------------------------------------


class RecordingActionExecutor:
    """Test strategy proving rollouts use the injected action boundary."""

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


class TestRolloutResult:
    """`RolloutResult.score` and `RolloutBatch` aggregation."""

    @pytest.fixture
    def trajectory(self) -> Trajectory:
        return Trajectory(task=Task(query="q"), steps=(), score=0.5)

    def test_score_success_is_one(self, trajectory: Trajectory) -> None:
        assert RolloutResult(trajectory=trajectory, success=True).score == 1.0

    def test_score_failure_is_zero(self, trajectory: Trajectory) -> None:
        assert RolloutResult(trajectory=trajectory, success=False).score == 0.0

    def test_mean_score_empty(self) -> None:
        assert RolloutBatch(results=()).mean_score == 0.0

    def test_mean_score_mixed(self, trajectory: Trajectory) -> None:
        batch = RolloutBatch(
            results=(
                RolloutResult(trajectory=trajectory, success=True),
                RolloutResult(trajectory=trajectory, success=False),
                RolloutResult(trajectory=trajectory, success=True),
            )
        )
        assert batch.mean_score == pytest.approx(2 / 3)
        assert batch.scores == [1.0, 0.0, 1.0]
        assert batch.trajectories == [trajectory, trajectory, trajectory]


class TestActionExecutors:
    """Action executor strategies."""

    async def test_null_executor_returns_empty_string(self) -> None:
        assert await NullActionExecutor().execute("search") == ""

    def test_action_executor_is_runtime_polymorphic(self) -> None:
        assert isinstance(RecordingActionExecutor({}), ActionExecutor)
        assert isinstance(NullActionExecutor(), ActionExecutor)


class TestRolloutRunner:
    """`RolloutRunner.run` loop termination rules."""

    @staticmethod
    def runner(solver: Solver, executor: ActionExecutor, max_steps: int = 10) -> RolloutRunner:
        return RolloutRunner(
            solver=solver, llm=ScriptedLLM(), max_steps=max_steps, action_executor=executor
        )

    async def test_uses_injected_action_executor(self) -> None:
        executor = RecordingActionExecutor({"search": RolloutRunner.TERMINATE_SUCCESS})
        runner = self.runner(StaticSolver(action="search"), executor, max_steps=2)
        result = await runner.run(make_sample_graph(), Task(query="q"))
        assert result.success
        assert executor.actions == ["search"]

    async def test_cancellation_propagates_through_action_executor(self) -> None:
        executor = HangingActionExecutor()
        runner = self.runner(StaticSolver(action="search"), executor, max_steps=50)
        rollout = asyncio.create_task(runner.run(make_sample_graph(), Task(query="q")))
        await executor.started.wait()
        rollout.cancel()
        with pytest.raises(asyncio.CancelledError):
            await rollout

    async def test_max_steps_zero_does_nothing(self) -> None:
        runner = self.runner(StaticSolver(action="FINISH"), NullActionExecutor(), max_steps=0)
        result = await runner.run(make_sample_graph(), Task(query="q"))
        assert result.success is False
        assert result.trajectory.score == 0.0
        assert result.trajectory.steps == ()

    async def test_doom_loop_aborts(self) -> None:
        solver = SequenceSolver(actions=["search", "search", "FINISH"])
        result = await self.runner(solver, NullActionExecutor()).run(
            make_sample_graph(), Task(query="q")
        )
        assert result.success is False
        assert result.trajectory.steps == (("search", ""),)

    async def test_terminate_success_marker(self) -> None:
        executor = RecordingActionExecutor({"search": RolloutRunner.TERMINATE_SUCCESS})
        result = await self.runner(StaticSolver(action="search"), executor).run(
            make_sample_graph(), Task(query="q")
        )
        assert result.success is True
        assert result.trajectory.score == 1.0

    async def test_terminate_failure_marker(self) -> None:
        executor = RecordingActionExecutor({"search": RolloutRunner.TERMINATE_FAILURE})
        result = await self.runner(StaticSolver(action="search"), executor).run(
            make_sample_graph(), Task(query="q")
        )
        assert result.success is False
        assert result.trajectory.score == 0.0
        assert executor.actions == ["search"]

    async def test_run_all_keeps_task_order(self) -> None:
        executor = RecordingActionExecutor({"search": RolloutRunner.TERMINATE_SUCCESS})
        batch = await self.runner(StaticSolver(action="search"), executor).run_all(
            make_sample_graph(), [Task(query="first"), Task(query="second")]
        )
        assert [trajectory.task.query for trajectory in batch.trajectories] == [
            "first",
            "second",
        ]
        assert batch.mean_score == 1.0

    def test_terminal_markers_distinct(self) -> None:
        assert RolloutRunner.TERMINATE_SUCCESS != RolloutRunner.TERMINATE_FAILURE
        assert RolloutRunner.TERMINATE_SUCCESS.startswith("__methodos_")
        assert RolloutRunner.TERMINATE_FAILURE.startswith("__methodos_")


# ----------------------------------------------------------------------------
# Refiner
# ----------------------------------------------------------------------------


class TestRefiner:
    async def test_parses_valid_json(self) -> None:
        edits_json = json.dumps(
            [
                {"kind": "add_node", "node": {"id": "verify", "description": "verify answer"}},
                {
                    "kind": "add_edge",
                    "edge": {
                        "src": "answer",
                        "dst": "verify",
                        "relation": "leads_to",
                        "attribute": {
                            "condition": "produced",
                            "guidance": "check",
                            "pitfalls": "skip",
                        },
                    },
                },
            ]
        )
        llm = ScriptedLLM(responses=[edits_json])
        graph = make_sample_graph()
        result = await Refiner(llm=llm).propose(
            graph=graph,
            traces=[],
            rejected=[],
        )
        assert len(result) == 2
        assert isinstance(result[0], EditAddNode)
        assert result[0].node.id == "verify"

    async def test_strips_markdown_fences(self) -> None:
        fenced = '```json\n[{"kind": "add_node", "node": {"id": "v"}}]\n```'
        result = await Refiner(llm=ScriptedLLM(responses=[fenced])).propose(
            graph=make_sample_graph(),
            traces=[],
            rejected=[],
        )
        assert len(result) == 1

    async def test_invalid_json_returns_empty(self) -> None:
        llm = ScriptedLLM(responses=["not json at all"])
        result = await Refiner(llm=llm).propose(
            graph=make_sample_graph(),
            traces=[],
            rejected=[],
        )
        assert result == []

    async def test_non_list_returns_empty(self) -> None:
        llm = ScriptedLLM(responses=['{"not": "a list"}'])
        result = await Refiner(llm=llm).propose(
            graph=make_sample_graph(),
            traces=[],
            rejected=[],
        )
        assert result == []

    async def test_malformed_edit_dropped_with_warning(self) -> None:
        """A non-conforming item is dropped; the rest parse."""
        llm = ScriptedLLM(
            responses=[
                json.dumps(
                    [
                        {"kind": "add_node", "node": {"id": "ok"}},
                        {"kind": "add_node", "node": {"id": ".starts_with_dot"}},
                    ]
                )
            ]
        )
        result = await Refiner(llm=llm).propose(
            graph=make_sample_graph(),
            traces=[],
            rejected=[],
        )
        assert len(result) == 1
        first_edit = result[0]
        assert isinstance(first_edit, EditAddNode)
        assert first_edit.node.id == "ok"

    async def test_unknown_kind_dropped(self) -> None:
        llm = ScriptedLLM(
            responses=[
                json.dumps(
                    [
                        {"kind": "add_node", "node": {"id": "ok"}},
                        {"kind": "make_coffee", "intensity": "high"},
                    ]
                )
            ]
        )
        result = await Refiner(llm=llm).propose(
            graph=make_sample_graph(),
            traces=[],
            rejected=[],
        )
        assert len(result) == 1

    async def test_prompt_includes_graph_and_traces(self) -> None:
        llm = ScriptedLLM(responses=["[]"])
        t = Trajectory(task=Task(query="Q"), steps=(("a", "b"),), score=1.0)
        await Refiner(llm=llm).propose(
            graph=make_sample_graph(),
            traces=[t],
            rejected=[],
        )
        user_prompt = llm.calls[0]["user"]
        assert "Q" in user_prompt
        assert "A: a" in user_prompt
        assert "O: b" in user_prompt
        assert "test" in user_prompt  # graph id

    async def test_prompt_includes_rejection_history(self) -> None:
        llm = ScriptedLLM(responses=["[]"])
        rejection_edit = EditAddNode(node=Node(id="rej"))
        await Refiner(llm=llm).propose(
            graph=make_sample_graph(),
            traces=[],
            rejected=[(rejection_edit, 0.3)],
        )
        user_prompt = llm.calls[0]["user"]
        assert "REJECTED" in user_prompt
        assert "rej" in user_prompt

    async def test_system_prompt_is_set(self) -> None:
        llm = ScriptedLLM(responses=["[]"])
        await Refiner(llm=llm).propose(
            graph=make_sample_graph(),
            traces=[],
            rejected=[],
        )
        assert llm.calls[0]["system"] == Refiner.SYSTEM_PROMPT


# ----------------------------------------------------------------------------
# StructuralCheck
# ----------------------------------------------------------------------------


class TestStructuralCheck:
    def test_returns_new_graph_on_success(self) -> None:
        graph = make_sample_graph()
        attr = Attribute(condition="verified", guidance="loop back", pitfalls="skip")
        # Add a new node with an edge to the terminal — every node can
        # still reach the terminal, so validation passes.
        candidate = StructuralCheck().candidate(
            graph,
            [
                EditAddNode(node=Node(id="verify", description="verify answer")),
                EditAddEdge(
                    edge=Edge(
                        src="verify",
                        dst="answer",
                        relation=Relation.LEADS_TO,
                        attribute=attr,
                    )
                ),
            ],
        )
        assert candidate is not None
        assert "verify" in candidate.nodes
        # Original unchanged
        assert "verify" not in graph.nodes

    def test_returns_none_on_malformed_edit(self) -> None:
        graph = make_sample_graph()
        # Add a node that already exists → raises in apply_edits
        result = StructuralCheck().candidate(
            graph,
            [EditAddNode(node=Node(id="search"))],  # duplicate
        )
        assert result is None

    def test_returns_none_on_introducing_cycle_when_disallowed(self) -> None:
        # Start → search → answer → start (cycle, no terminal reachable)
        attr = Attribute(condition="c", guidance="g", pitfalls="p")
        graph = ProceduralGraph(
            id="g",
            nodes={
                "start": Node(id="start"),
                "search": Node(id="search"),
                "answer": Node(id="answer"),
            },
            edges=[
                Edge(src="start", dst="search", relation=Relation.LEADS_TO, attribute=attr),
                Edge(src="search", dst="answer", relation=Relation.LEADS_TO, attribute=attr),
            ],
            terminal_ids={"answer"},
        )
        # Adding an answer→start edge creates a cycle AND breaks terminal reachability.
        cycle_edit = EditAddEdge(
            edge=Edge(
                src="answer",
                dst="start",
                relation=Relation.LEADS_TO,
                attribute=attr,
            )
        )
        candidate = StructuralCheck(allow_cycles=False).candidate(graph, [cycle_edit])
        assert candidate is None

    def test_allows_cycles_when_enabled(self) -> None:
        attr = Attribute(condition="c", guidance="g", pitfalls="p")
        graph = ProceduralGraph(
            id="g",
            nodes={"a": Node(id="a"), "b": Node(id="b")},
            edges=[
                Edge(src="a", dst="b", relation=Relation.LEADS_TO, attribute=attr),
                Edge(src="b", dst="a", relation=Relation.LEADS_TO, attribute=attr),
            ],
            terminal_ids={"a", "b"},
        )
        candidate = StructuralCheck(allow_cycles=True).candidate(
            graph, [EditDeleteNode(node_id="a")]
        )
        assert candidate is not None  # node a deleted, still valid


# ----------------------------------------------------------------------------
# RejectionMemory
# ----------------------------------------------------------------------------


class TestRejectionMemory:
    def test_construction_rejects_non_positive_max_size(self) -> None:
        with pytest.raises(ValueError, match="max_size must be positive"):
            RejectionMemory(max_size=0)
        with pytest.raises(ValueError, match="max_size must be positive"):
            RejectionMemory(max_size=-1)

    def test_empty_add_does_nothing(self) -> None:
        mem = RejectionMemory(max_size=10)
        mem.add([], 0.5)
        assert len(mem) == 0

    def test_records_marker(self) -> None:
        mem = RejectionMemory(max_size=10)
        edit = EditAddNode(node=Node(id="x"))
        mem.add([edit], 0.3)
        snap = mem.snapshot()
        assert len(snap) == 1
        first_edit = snap[0][0]
        assert isinstance(first_edit, EditAddNode)
        assert first_edit.node.id == "x"
        assert snap[0][1] == 0.3

    def test_evicts_oldest_at_capacity(self) -> None:
        mem = RejectionMemory(max_size=2)
        e1 = EditAddNode(node=Node(id="a"))
        e2 = EditAddNode(node=Node(id="b"))
        e3 = EditAddNode(node=Node(id="c"))
        mem.add([e1], 0.1)
        mem.add([e2], 0.2)
        mem.add([e3], 0.3)
        snap = mem.snapshot()
        assert len(snap) == 2
        first_edit = snap[0][0]
        second_edit = snap[1][0]
        assert isinstance(first_edit, EditAddNode)
        assert isinstance(second_edit, EditAddNode)
        assert first_edit.node.id == "b"
        assert second_edit.node.id == "c"

    def test_len(self) -> None:
        mem = RejectionMemory(max_size=10)
        assert len(mem) == 0
        mem.add([EditAddNode(node=Node(id="a"))], 0.0)
        assert len(mem) == 1


# ----------------------------------------------------------------------------
# EvolutionEngine
# ----------------------------------------------------------------------------


class TestEvolutionEngineConstruction:
    def test_rejects_non_positive_k_rounds(self) -> None:
        with pytest.raises(ValueError, match="k_rounds must be positive"):
            EvolutionEngine(
                llm=ScriptedLLM(),
                repo=InMemoryRepository(),
                train_tasks=[],
                val_tasks=[],
                solver=StaticSolver(),
                k_rounds=0,
            )

    def test_rejects_non_positive_l_max(self) -> None:
        with pytest.raises(ValueError, match="l_max_tokens must be positive"):
            EvolutionEngine(
                llm=ScriptedLLM(),
                repo=InMemoryRepository(),
                train_tasks=[],
                val_tasks=[],
                solver=StaticSolver(),
                l_max_tokens=0,
            )

    def test_rejects_non_positive_max_steps(self) -> None:
        with pytest.raises(ValueError, match="max_steps must be positive"):
            EvolutionEngine(
                llm=ScriptedLLM(),
                repo=InMemoryRepository(),
                train_tasks=[],
                val_tasks=[],
                solver=StaticSolver(),
                max_steps=0,
            )


class ScriptedRoundLLM(LLMClient):
    """LLM whose response is computed by a function over the call index.

    The callable receives `(call_index, user_prompt)`. Use the prompt
    content to discriminate refiner calls from rollout-guidance calls
    (refiner prompts contain "Propose a JSON array of edits.").
    """

    def __init__(self, fn: Callable[[int, str], str]) -> None:
        self.fn = fn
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
        del budget_scope
        self.calls.append(user)
        return self.fn(len(self.calls) - 1, user)

    def is_refiner_call(self, index: int) -> bool:
        return "Propose a JSON array of edits." in self.calls[index]


class RejectAllGate:
    """Acceptance gate that rejects every candidate."""

    def accepts(self, *, candidate: RolloutBatch, incumbent: RolloutBatch) -> bool:
        del candidate, incumbent
        return False


class TestMeanScoreGate:
    """The paper's `S_cand >= S_prev` rule."""

    @staticmethod
    def batch(*successes: bool) -> RolloutBatch:
        trajectory = Trajectory(task=Task(query="q"), steps=(), score=0.0)
        return RolloutBatch(
            results=tuple(RolloutResult(trajectory=trajectory, success=s) for s in successes)
        )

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


class TestEvolutionEngineRun:
    """Algorithm 1 behavior end-to-end with deterministic doubles."""

    async def test_accepts_initial_when_no_edits(self) -> None:
        # Refiner returns no edits → initial graph survives; engine
        # still runs K rounds and returns the same graph.
        llm = ScriptedRoundLLM(lambda i, _: "[]")
        engine = EvolutionEngine(
            llm=llm,
            repo=InMemoryRepository(),
            train_tasks=[Task(query="t1"), Task(query="t2")],
            val_tasks=[Task(query="v1")],
            solver=StaticSolver(action="FINISH"),
            k_rounds=3,
        )
        graph = make_sample_graph()
        result = await engine.run(graph)
        # No edits proposed; same graph returned (deep copy).
        assert result.id == graph.id

    async def test_accepts_valid_candidate_on_improvement(self) -> None:
        # The refiner proposes a valid add_node + add_edge pair; the
        # rollout LLM is fed empty guidance text (no JSON).
        def script(i: int, user: str) -> str:
            if "Propose a JSON array of edits." in user:
                return json.dumps(
                    [
                        {"kind": "add_node", "node": {"id": "verify", "description": "verify"}},
                        {
                            "kind": "add_edge",
                            "edge": {
                                "src": "verify",
                                "dst": "answer",
                                "relation": "leads_to",
                                "attribute": {
                                    "condition": "verified",
                                    "guidance": "loop back",
                                    "pitfalls": "skip",
                                },
                            },
                        },
                    ]
                )
            return ""

        llm = ScriptedRoundLLM(script)
        engine = EvolutionEngine(
            llm=llm,
            repo=InMemoryRepository(),
            train_tasks=[Task(query="t")],
            val_tasks=[Task(query="v")],
            solver=StaticSolver(action="FINISH"),
            k_rounds=1,
        )
        result = await engine.run(make_sample_graph())
        assert "verify" in result.nodes  # accepted

    async def test_rejects_structurally_invalid_candidate(self) -> None:
        # Refiner proposes a duplicate node (structurally invalid).
        def script(i: int, user: str) -> str:
            if "Propose a JSON array of edits." in user:
                return json.dumps(
                    [
                        {"kind": "add_node", "node": {"id": "search"}},  # duplicate
                    ]
                )
            return ""

        llm = ScriptedRoundLLM(script)
        engine = EvolutionEngine(
            llm=llm,
            repo=InMemoryRepository(),
            train_tasks=[Task(query="t")],
            val_tasks=[Task(query="v")],
            solver=StaticSolver(action="FINISH"),
            k_rounds=1,
        )
        result = await engine.run(make_sample_graph())
        assert "search" in result.nodes  # original still there, no change
        assert len(engine.rejection) == 1  # rejected candidate recorded

    async def test_rejection_memory_included_in_next_prompt(self) -> None:
        # Round 1 refiner rejects a duplicate node; round 2 refiner
        # prompt must contain the REJECTED marker.
        def script(i: int, user: str) -> str:
            if "Propose a JSON array of edits." in user:
                return json.dumps(
                    [
                        {"kind": "add_node", "node": {"id": "search"}},  # duplicate
                    ]
                )
            return ""

        llm = ScriptedRoundLLM(script)
        engine = EvolutionEngine(
            llm=llm,
            repo=InMemoryRepository(),
            train_tasks=[Task(query="t")],
            val_tasks=[Task(query="v")],
            solver=StaticSolver(action="FINISH"),
            k_rounds=2,
        )
        await engine.run(make_sample_graph())
        # Round-2 refiner is the second refiner call.
        refiner_indices = [i for i, call in enumerate(llm.calls) if llm.is_refiner_call(i)]
        assert len(refiner_indices) == 2, "expected 2 refiner calls"
        assert "REJECTED" in llm.calls[refiner_indices[1]]

    async def test_persists_final_graph(self) -> None:
        repo = InMemoryRepository()
        llm = ScriptedRoundLLM(lambda i, _: "[]")
        engine = EvolutionEngine(
            llm=llm,
            repo=repo,
            train_tasks=[Task(query="t")],
            val_tasks=[Task(query="v")],
            solver=StaticSolver(action="FINISH"),
            k_rounds=1,
        )
        graph = make_sample_graph()
        result = await engine.run(graph)
        loaded = await repo.load_graph(result.id)
        assert loaded.id == result.id
        assert len(repo.evolution_events) == 1
        assert repo.evolution_events[0].outcome == "accepted"

    async def test_persists_versioned_graph_with_compare_and_swap(
        self,
        tmp_path: Path,
    ) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "evolution.db")
        graph = make_sample_graph()
        await repo.save_graph(graph)
        engine = EvolutionEngine(
            llm=ScriptedRoundLLM(lambda i, _: "[]"),
            repo=repo,
            train_tasks=[],
            val_tasks=[],
            solver=StaticSolver(action="FINISH"),
            k_rounds=1,
        )

        result = await engine.run(graph)

        assert result.revision == 1
        assert (await repo.load_graph(graph.id)).revision == 1

    async def test_persists_rejected_score_event(self) -> None:
        llm = ScriptedRoundLLM(
            lambda i, user: (
                json.dumps(
                    [
                        {"kind": "add_node", "node": {"id": "verify"}},
                        {
                            "kind": "add_edge",
                            "edge": {
                                "src": "search",
                                "dst": "verify",
                                "relation": "leads_to",
                                "attribute": {
                                    "condition": "check",
                                    "guidance": "verify",
                                    "pitfalls": "skip",
                                },
                            },
                        },
                        {
                            "kind": "add_edge",
                            "edge": {
                                "src": "verify",
                                "dst": "answer",
                                "relation": "leads_to",
                                "attribute": {
                                    "condition": "checked",
                                    "guidance": "answer",
                                    "pitfalls": "skip",
                                },
                            },
                        },
                    ]
                )
                if "Propose a JSON array of edits." in user
                else ""
            )
        )
        repo = InMemoryRepository()
        engine = EvolutionEngine(
            gate=RejectAllGate(),
            llm=llm,
            repo=repo,
            train_tasks=[Task(query="t")],
            val_tasks=[Task(query="v")],
            solver=StaticSolver(action="FINISH"),
            k_rounds=1,
        )

        await engine.run(make_sample_graph())

        assert repo.evolution_events[0].outcome == "rejected_score"


class TestRefinerResponseParser:
    """`RefinerResponseParser.parse` edge cases."""

    def test_fence_without_newline_is_not_json(self) -> None:
        assert RefinerResponseParser().parse("```[]```") == []

    def test_non_dict_items_are_skipped(self) -> None:
        raw = json.dumps([1, "x", {"kind": "delete_node", "node_id": "a"}])
        edits = RefinerResponseParser().parse(raw)
        assert [edit.kind for edit in edits] == ["delete_node"]

    def test_every_edit_kind_parses(self) -> None:
        attribute = {"condition": "c", "guidance": "g", "pitfalls": "p"}
        raw = json.dumps(
            [
                {"kind": "add_node", "node": {"id": "a"}},
                {"kind": "delete_node", "node_id": "a"},
                {
                    "kind": "add_edge",
                    "edge": {
                        "src": "a",
                        "dst": "b",
                        "relation": "leads_to",
                        "attribute": attribute,
                    },
                },
                {"kind": "delete_edge", "src": "a", "dst": "b", "relation": "requires"},
                {
                    "kind": "update_attr",
                    "src": "a",
                    "dst": "b",
                    "relation": "replaces",
                    "attribute": attribute,
                },
            ]
        )
        kinds = [edit.kind for edit in RefinerResponseParser().parse(raw)]
        assert kinds == ["add_node", "delete_node", "add_edge", "delete_edge", "update_attr"]


class TestRefinerSystemPrompt:
    def test_prompt_mentions_required_keys(self) -> None:
        assert "JSON" in Refiner.SYSTEM_PROMPT
        assert "add_node" in Refiner.SYSTEM_PROMPT
        assert "add_edge" in Refiner.SYSTEM_PROMPT
        assert "leads_to" in Refiner.SYSTEM_PROMPT
        assert "attribute" in Refiner.SYSTEM_PROMPT

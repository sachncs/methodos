"""Exact-output contracts of `methodos.evolution`: prompts, events and decisions.

These tests pin the full structured-log payloads, prompt layout and audit
events that operators and the refiner rely on, so a change to any field is
caught (they also keep the mutation score of the package above 80%).
"""

from __future__ import annotations

import json
from collections.abc import MutableMapping, Sequence
from typing import Any

import pytest
from structlog.testing import capture_logs

from methodos.adapter import AgentState
from methodos.domain.edits import EditAddNode, EditDeleteNode
from methodos.domain.schema import Node
from methodos.evolution import (
    AcceptanceGate,
    EvolutionEngine,
    MeanScoreGate,
    PairedBootstrapGate,
    Refiner,
    RefinerResponseParser,
    Rejection,
    RejectionMemory,
    RolloutBatch,
    RolloutResult,
    RolloutRunner,
    StructuralCheck,
    TraceTail,
    TrainingStrides,
)
from methodos.storage import EvolutionEvent, Task, Trajectory
from tests.conftest import InMemoryRepository, SampleGraphs, ScriptedLLM, StaticSolver
from tests.test_evolution import EditPayloads, RefinerScriptLLM, RejectAllGate

LogEntry = MutableMapping[str, Any]


class EventLog:
    """Helpers to select captured structlog entries."""

    @staticmethod
    def named(logs: Sequence[LogEntry], name: str) -> list[LogEntry]:
        """Return the entries whose event is `name`, in order."""
        return [entry for entry in logs if entry["event"] == name]

    @staticmethod
    def only(logs: Sequence[LogEntry], name: str) -> LogEntry:
        """Return the single entry whose event is `name`."""
        (entry,) = EventLog.named(logs, name)
        return entry


class RecordingSolver:
    """Solver that finishes at once and records every state it sees."""

    def __init__(self) -> None:
        self.states: list[AgentState] = []

    async def step(self, state: AgentState) -> str:
        self.states.append(state)
        return "FINISH"


class RecordingScorer:
    """Scorer that records the task of every rollout and returns 0.5."""

    def __init__(self) -> None:
        self.tasks: list[Task] = []

    async def score(self, task: Task, steps: Sequence[tuple[str, str]], success: bool) -> float:
        del steps, success
        self.tasks.append(task)
        return 0.5


class EngineScenario:
    """Runs one round of the engine on the three-node sample graph."""

    @staticmethod
    async def run(
        reply: str, gate: AcceptanceGate | None = None
    ) -> tuple[list[LogEntry], InMemoryRepository, EvolutionEngine]:
        """Run the engine with a scripted refiner reply and capture its logs."""
        repo = InMemoryRepository()
        graph = SampleGraphs.three_node()
        await repo.save_graph(graph)
        engine = EvolutionEngine(
            llm=RefinerScriptLLM(reply),
            repo=repo,
            train_tasks=[Task(query="t1"), Task(query="t2")],
            val_tasks=[Task(query="v1")],
            solver=StaticSolver(action="FINISH"),
            k_rounds=1,
            gate=gate,
        )
        with capture_logs() as logs:
            await engine.run(graph)
        return logs, repo, engine

    @staticmethod
    def event_fields(event: EvolutionEvent) -> tuple[Any, ...]:
        """Return the persisted fields of an evolution event except its timestamp."""
        return (
            event.graph_id,
            event.round_index,
            event.outcome,
            event.current_score,
            event.candidate_score,
            event.edit_count,
        )


class TestEngineEvents:
    """Full payloads of the events of one evolution round."""

    async def test_accepted_round_payloads(self) -> None:
        logs, repo, _ = await EngineScenario.run(EditPayloads.verify_step())
        assert EventLog.only(logs, "evolution_started") == {
            "event": "evolution_started",
            "log_level": "info",
            "graph_id": "test",
            "revision": 0,
            "rounds": 1,
            "train_size": 2,
            "val_size": 1,
            "gate": "MeanScoreGate",
            "val_score": 0.0,
        }
        assert EventLog.only(logs, "evolution_round_started") == {
            "event": "evolution_round_started",
            "log_level": "info",
            "graph_id": "test",
            "round_index": 1,
            "current_score": 0.0,
        }
        assert EventLog.only(logs, "refiner_edits_proposed") == {
            "event": "refiner_edits_proposed",
            "log_level": "info",
            "graph_id": "test",
            "trace_count": 2,
            "rejection_count": 0,
            "edit_count": 2,
            "kinds": ["add_node", "add_edge"],
        }
        assert EventLog.only(logs, "candidate_prepared") == {
            "event": "candidate_prepared",
            "log_level": "debug",
            "graph_id": "test",
            "edit_count": 2,
        }
        assert EventLog.only(logs, "evolution_round_accepted") == {
            "event": "evolution_round_accepted",
            "log_level": "info",
            "graph_id": "test",
            "round_index": 1,
            "outcome": "accepted",
            "current_score": 0.0,
            "candidate_score": 0.0,
            "edit_count": 2,
            "edit_kinds": ["add_node", "add_edge"],
            "diagnostics": [],
        }
        assert EventLog.only(logs, "evolution_finished") == {
            "event": "evolution_finished",
            "log_level": "info",
            "graph_id": "test",
            "rounds": 1,
            "val_score": 0.0,
            "rejections": 0,
        }
        assert EventLog.only(logs, "evolved_graph_saved") == {
            "event": "evolved_graph_saved",
            "log_level": "info",
            "graph_id": "test",
            "revision": 1,
        }
        assert [EngineScenario.event_fields(event) for event in repo.evolution_events] == [
            ("test", 1, "accepted", 0.0, 0.0, 2)
        ]

    async def test_rollout_payloads(self) -> None:
        logs, _, _ = await EngineScenario.run("[]")
        batches = EventLog.named(logs, "rollout_batch_completed")
        assert batches[:2] == [
            {
                "event": "rollout_batch_completed",
                "log_level": "info",
                "graph_id": "test",
                "task_count": 1,
                "mean_score": 0.0,
            },
            {
                "event": "rollout_batch_completed",
                "log_level": "info",
                "graph_id": "test",
                "task_count": 2,
                "mean_score": 0.0,
            },
        ]
        assert EventLog.named(logs, "rollout_completed")[0] == {
            "event": "rollout_completed",
            "log_level": "debug",
            "graph_id": "test",
            "success": False,
            "score": 0.0,
            "step_count": 1,
        }
        assert EventLog.named(logs, "rollout_doom_loop_aborted")[0] == {
            "event": "rollout_doom_loop_aborted",
            "log_level": "warning",
            "graph_id": "test",
            "action": "FINISH",
        }

    async def test_structural_rejection_payloads(self) -> None:
        logs, repo, _ = await EngineScenario.run(EditPayloads.duplicate_node())
        reason = "node 'search' already exists"
        assert EventLog.only(logs, "candidate_edit_rejected") == {
            "event": "candidate_edit_rejected",
            "log_level": "info",
            "graph_id": "test",
            "reason": reason,
        }
        assert EventLog.only(logs, "rejection_recorded") == {
            "event": "rejection_recorded",
            "log_level": "debug",
            "edit_count": 1,
            "val_score": None,
            "diagnostics": [f"edit_failed: {reason}"],
            "size": 1,
        }
        assert EventLog.only(logs, "evolution_round_rejected")["edit_count"] == 1
        assert [EngineScenario.event_fields(event) for event in repo.evolution_events] == [
            ("test", 1, "rejected_structural", 0.0, None, 1)
        ]

    async def test_score_rejection_persists_round_fields(self) -> None:
        logs, repo, _ = await EngineScenario.run(EditPayloads.verify_detour(), RejectAllGate())
        assert EventLog.only(logs, "rejection_recorded")["val_score"] == 0.0
        assert [EngineScenario.event_fields(event) for event in repo.evolution_events] == [
            ("test", 1, "rejected_score", 0.0, 0.0, 3)
        ]


class TestEngineConfiguration:
    """Documented defaults and the smallest accepted values."""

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

    def test_defaults(self) -> None:
        engine = self.engine()
        assert engine.rounds == 10
        assert engine.rejection.max_size == 32
        assert engine.structure.allow_cycles is False
        assert engine.runner.max_steps == 50

    def test_accepts_smallest_positive_values(self) -> None:
        engine = self.engine(k_rounds=1, l_max_tokens=1, max_steps=1, train_batch_size=1)
        assert (engine.rounds, engine.refiner.context_tokens, engine.runner.max_steps) == (1, 1, 1)
        assert engine.train.stride == 1

    def test_stride_of_one_is_valid(self) -> None:
        strides = TrainingStrides(tasks=(Task(query="a"), Task(query="b")), stride=1)
        assert [task.query for task in strides.batch(2)] == ["b"]


class TestRolloutRunnerContracts:
    """What the solver and the scorer receive."""

    async def test_solver_and_scorer_see_the_task(self) -> None:
        solver = RecordingSolver()
        scorer = RecordingScorer()
        runner = RolloutRunner(solver=solver, llm=ScriptedLLM(), max_steps=3, scorer=scorer)
        result = await runner.run(SampleGraphs.three_node(), Task(query="the query"))
        assert [state.query for state in solver.states] == ["the query", "the query"]
        assert scorer.tasks == [Task(query="the query")]
        assert result.score == 0.5


class TestTraceTailContracts:
    """Exact rendering of the trace tail."""

    TRACES = (
        Trajectory(task=Task(query="q1"), steps=(("a", "o"),), score=1.0),
        Trajectory(task=Task(query="q2"), steps=(), score=0.0),
    )

    def test_renders_chunks_joined_by_newline(self) -> None:
        assert TraceTail(max_tokens=1000).render(self.TRACES) == (
            "# Task: q1 | score: 1.0\n\n  A: a\n  O: o\n\n# Task: q2 | score: 0.0\n"
        )

    def test_one_token_keeps_last_four_characters(self) -> None:
        assert TraceTail(max_tokens=1).render(self.TRACES) == "0.0\n"


class TestParserContracts:
    """Fence handling and the parser's warnings."""

    def test_closing_fence_without_newline(self) -> None:
        raw = '```json\n[{"kind": "delete_node", "node_id": "a"}]```'
        assert RefinerResponseParser().parse(raw) == [EditDeleteNode(node_id="a")]

    def test_dropped_edit_payload(self) -> None:
        raw = json.dumps([{"kind": "add_node", "node": {"id": ".bad"}}])
        with capture_logs() as logs:
            assert RefinerResponseParser().parse(raw) == []
        assert logs == [
            {
                "event": "refiner_edit_dropped",
                "log_level": "warning",
                "kind": "add_node",
                "error_count": 1,
            }
        ]

    def test_not_json_payload_previews_200_characters(self) -> None:
        raw = "x" * 300
        with capture_logs() as logs:
            assert RefinerResponseParser().parse(raw) == []
        assert logs == [
            {"event": "refiner_response_not_json", "log_level": "warning", "preview": "x" * 200}
        ]

    def test_not_list_payload(self) -> None:
        with capture_logs() as logs:
            assert RefinerResponseParser().parse('{"a": 1}') == []
        assert logs == [
            {"event": "refiner_response_not_list", "log_level": "warning", "payload_type": "dict"}
        ]


class TestRefinerPromptContracts:
    """Exact layout of the refiner's user prompt."""

    def test_layout_with_rejections(self) -> None:
        graph = SampleGraphs.three_node()
        rejected = [
            Rejection(edits=(EditAddNode(node=Node(id="x")),), val_score=0.5),
            Rejection(edits=(EditDeleteNode(node_id="y"),), diagnostics=("d",)),
        ]
        prompt = Refiner(llm=ScriptedLLM()).user_prompt(graph, [], rejected)
        assert prompt == (
            "# Current graph (id=test, 3 nodes, 2 edges)\n"
            f"{graph.model_dump_json(indent=2)}\n\n"
            "# Recent trajectories (newest at the end)\n\n\n"
            f"# Rejection history\n{rejected[0].render()}\n{rejected[1].render()}\n\n"
            "Propose a JSON array of edits."
        )

    def test_layout_without_rejections(self) -> None:
        prompt = Refiner(llm=ScriptedLLM()).user_prompt(SampleGraphs.three_node(), [], [])
        assert "\n\n# Rejection history\n(no rejected edits yet)\n\n" in prompt


class TestGateContracts:
    """Gate decisions, their bounds and their event payloads."""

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

    def test_lower_bound_is_the_lower_quantile_not_the_minimum(self) -> None:
        gate = PairedBootstrapGate(resamples=2000, seed=0)
        differences = [1.0, 0.0] * 5
        resampled_minimum = 0.1
        assert gate.lower_bound(differences) > resampled_minimum
        assert gate.lower_bound(differences) < 0.5

    def test_mismatched_tasks_message(self) -> None:
        with pytest.raises(
            ValueError, match=r"^paired gate needs both batches scored on the same tasks$"
        ):
            PairedBootstrapGate().differences(
                candidate=self.batch(1.0), incumbent=self.batch(1.0, 0.0)
            )

    def test_decision_payloads(self) -> None:
        with capture_logs() as logs:
            MeanScoreGate().accepts(candidate=self.batch(1.0), incumbent=self.batch(0.5))
            PairedBootstrapGate(resamples=10, min_improvement=0.25).accepts(
                candidate=self.batch(1.0), incumbent=self.batch(0.5)
            )
            PairedBootstrapGate().accepts(candidate=self.batch(), incumbent=self.batch())
        assert logs == [
            {
                "event": "mean_score_gate_decided",
                "log_level": "debug",
                "candidate_score": 1.0,
                "incumbent_score": 0.5,
                "accepted": True,
            },
            {
                "event": "paired_bootstrap_gate_decided",
                "log_level": "debug",
                "task_count": 1,
                "lower_bound": 0.5,
                "min_improvement": 0.25,
                "accepted": True,
            },
            {
                "event": "paired_bootstrap_gate_decided",
                "log_level": "debug",
                "accepted": False,
                "task_count": 0,
            },
        ]

    def test_structure_rejection_payload(self) -> None:
        edit = EditAddNode(node=Node(id="loose"))
        with capture_logs() as logs:
            prepared = StructuralCheck().prepare(SampleGraphs.three_node(), [edit])
        assert prepared.graph is None
        assert EventLog.only(logs, "candidate_structure_rejected") == {
            "event": "candidate_structure_rejected",
            "log_level": "info",
            "graph_id": "test",
            "codes": ["unreachable_from_terminal"],
        }


class TestRejectionMemoryContracts:
    """Payloads of the rejection-memory events."""

    def test_skip_and_evict_payloads(self) -> None:
        memory = RejectionMemory(max_size=1)
        edits = (EditAddNode(node=Node(id="a")),)
        with capture_logs() as logs:
            memory.add(Rejection(edits=(), val_score=0.4))
            memory.add(Rejection(edits=edits, val_score=0.1))
            memory.add(Rejection(edits=edits, val_score=0.2))
        assert EventLog.only(logs, "rejection_skipped_empty") == {
            "event": "rejection_skipped_empty",
            "log_level": "debug",
            "val_score": 0.4,
        }
        assert EventLog.only(logs, "rejection_evicted") == {
            "event": "rejection_evicted",
            "log_level": "debug",
            "max_size": 1,
        }

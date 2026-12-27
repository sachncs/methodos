"""Tests for `eval.hotpotqa` helpers (EM, F1, task loading, paired runner)."""

from __future__ import annotations

import builtins
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
from pydantic import BaseModel

from eval.hotpotqa.records import DEFAULT_RESULTS_DIR
from eval.hotpotqa.run import EvaluationAgents, HotpotQAEvaluation
from eval.hotpotqa.scoring import AnswerScorer, EvalResult
from eval.hotpotqa.solver import EchoSearch, ReactReply
from eval.hotpotqa.tasks import DEFAULT_DATA_DIR, HotpotQADataset, HotpotQATask
from methodos.domain.schema import Node, ProceduralGraph
from tests.support.base import MethodosTestCase


class RecordingImport:
    """`builtins.__import__` replacement that records every imported name."""

    def __init__(self) -> None:
        self.original = builtins.__import__
        self.names: list[str] = []

    def __call__(
        self,
        name: str,
        globals: Mapping[str, object] | None = None,
        locals: Mapping[str, object] | None = None,
        fromlist: Sequence[str] = (),
        level: int = 0,
    ) -> object:
        self.names.append(name)
        return self.original(name, globals, locals, fromlist, level)


class CannedLLM:
    """`LLMClient` double that always returns the same completion."""

    def __init__(self, response: str) -> None:
        self.response = response
        self.calls = 0

    async def complete(
        self,
        *,
        system: str,
        user: str,
        json_schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
        budget_scope: str | None = None,
    ) -> str:
        self.calls += 1
        return self.response

    async def close(self) -> None:
        pass


class ScriptedRepliesLLM:
    """`LLMClient` double that returns scripted replies in order and keeps the prompts."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    async def complete(
        self,
        *,
        system: str,
        user: str,
        json_schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
        budget_scope: str | None = None,
    ) -> str:
        self.prompts.append(user)
        return self.replies.pop(0)

    async def close(self) -> None:
        pass


class RecordingSearch:
    """Search backend that records every query and returns a fixed passage."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    async def __call__(self, query: str) -> str:
        self.queries.append(query)
        return f"passage about {query}"


class TestNormalize:
    def test_lowercase_and_strip_whitespace(self) -> None:
        assert AnswerScorer.normalize("  Hello   World  ") == "hello world"

    def test_handles_empty_string(self) -> None:
        assert AnswerScorer.normalize("") == ""

    def test_collapses_multiple_spaces(self) -> None:
        assert AnswerScorer.normalize("a\n\t b") == "a b"


class TestExactMatch:
    def test_identical_strings_match(self) -> None:
        assert AnswerScorer.exact_match("Paris", "Paris") == 1.0

    def test_case_insensitive(self) -> None:
        assert AnswerScorer.exact_match("PARIS", "paris") == 1.0

    def test_whitespace_tolerant(self) -> None:
        assert AnswerScorer.exact_match("  Paris  ", "Paris") == 1.0

    def test_different_strings_no_match(self) -> None:
        assert AnswerScorer.exact_match("Paris", "London") == 0.0


class TestTokenF1:
    def test_identical_strings(self) -> None:
        assert AnswerScorer.token_f1("Paris", "Paris") == 1.0

    def test_no_overlap(self) -> None:
        assert AnswerScorer.token_f1("apple", "banana") == 0.0

    def test_partial_overlap(self) -> None:
        # "Paris France" vs "Paris Germany" → tokens "paris" overlaps
        f1 = AnswerScorer.token_f1("Paris France", "Paris Germany")
        assert 0.0 < f1 < 1.0

    def test_empty_predicted(self) -> None:
        assert AnswerScorer.token_f1("", "Paris") == 0.0

    def test_empty_gold(self) -> None:
        assert AnswerScorer.token_f1("Paris", "") == 0.0


class TestAggregate:
    def test_empty_results_are_zero(self) -> None:
        aggregates = AnswerScorer.aggregate([])
        assert (aggregates.em, aggregates.f1, aggregates.n) == (0.0, 0.0, 0)

    def test_averages_em_and_f1(self) -> None:
        rows = [
            EvalResult("1", "Q", "A", "A", True, 1.0, 1.0),
            EvalResult("2", "Q", "A", "B", True, 0.0, 0.5),
        ]
        aggregates = AnswerScorer.aggregate(rows)
        assert (aggregates.em, aggregates.f1, aggregates.n) == (0.5, 0.75, 2)


class TestLoadTasks:
    def test_loads_from_jsonl(self, tmp_path: Path) -> None:
        path = tmp_path / "tasks.jsonl"
        records = [
            {"_id": "1", "question": "Q1", "answer": "A1", "supporting_facts": ["fact1"]},
            {"_id": "2", "question": "Q2", "answer": "A2", "supporting_facts": []},
        ]
        path.write_text("\n".join(json.dumps(r) for r in records))

        tasks = list(HotpotQADataset.load_tasks(path=path))
        assert len(tasks) == 2
        assert isinstance(tasks[0], HotpotQATask)
        assert tasks[0].id == "1"
        assert tasks[0].question == "Q1"
        assert tasks[0].answer == "A1"
        assert tasks[0].supporting_facts == ("fact1",)
        assert tasks[1].supporting_facts == ()

    def test_respects_limit(self, tmp_path: Path) -> None:
        path = tmp_path / "tasks.jsonl"
        records = [
            {"_id": str(i), "question": f"Q{i}", "answer": f"A{i}", "supporting_facts": []}
            for i in range(10)
        ]
        path.write_text("\n".join(json.dumps(r) for r in records))

        tasks = list(HotpotQADataset.load_tasks(path=path, limit=3))
        assert len(tasks) == 3
        assert tasks[0].id == "0"

    def test_skips_empty_lines(self, tmp_path: Path) -> None:
        path = tmp_path / "tasks.jsonl"
        path.write_text(
            json.dumps({"_id": "1", "question": "Q", "answer": "A", "supporting_facts": []})
            + "\n\n\n"
            + json.dumps({"_id": "2", "question": "Q", "answer": "A", "supporting_facts": []})
            + "\n"
        )
        tasks = list(HotpotQADataset.load_tasks(path=path))
        assert len(tasks) == 2

    def test_default_data_dir_constant(self) -> None:
        assert Path.home() / ".methodos" / "eval_data" == DEFAULT_DATA_DIR
        assert HotpotQADataset().path == DEFAULT_DATA_DIR / "hotpotqa_dev_distractor.jsonl"


class TestHotpotQATaskToQuery:
    def test_returns_question(self) -> None:
        task = HotpotQATask(
            question="What is the capital of France?",
            answer="Paris",
            supporting_facts=(),
            id="1",
        )
        assert task.to_query() == "What is the capital of France?"


class TestHotpotQATaskIsFrozen:
    def test_dataclass_is_frozen(self) -> None:
        task = HotpotQATask(question="Q", answer="A", supporting_facts=(), id="1")
        with pytest.raises((AttributeError, Exception)):  # FrozenInstanceError
            task.question = "new"  # type: ignore[misc]


class TestDownloadIfMissing:
    def test_returns_path_when_already_exists(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """If JSONL is already at the dataset directory, return without calling datasets."""
        out = tmp_path / "hotpotqa_dev_distractor.jsonl"
        out.write_text('{"_id": "1", "question": "Q", "answer": "A", "supporting_facts": []}\n')

        # Verify datasets package is not even imported.
        recorder = RecordingImport()
        monkeypatch.setattr(builtins, "__import__", recorder)

        path = HotpotQADataset(directory=tmp_path).download_if_missing()
        assert path == out
        assert "datasets" not in recorder.names


class TestEchoSearch:
    async def test_echoes_query(self) -> None:
        assert await EchoSearch()("paris") == "(no results for: paris)"


class TestReactReply:
    def test_answer_is_the_first_line_after_the_last_marker(self) -> None:
        reply = ReactReply.parse(
            "Thought: note: two hops.\nAnswer: Animorphs\n\nI found that Animorphs is a series."
        )
        assert reply.answer == "Animorphs"

    def test_answer_on_the_line_after_a_bare_marker(self) -> None:
        assert ReactReply.parse("Answer:\n  Chief of Protocol\nbecause ...").answer == (
            "Chief of Protocol"
        )

    def test_search_query_is_the_first_line_after_the_last_marker(self) -> None:
        reply = ReactReply.parse("Search: Kiss and Tell 1945 film\nThen I will check the cast.")
        assert reply.answer is None
        assert reply.query == "Kiss and Tell 1945 film"

    def test_reply_without_markers_is_a_search_for_the_whole_text(self) -> None:
        assert ReactReply.parse("  Corliss Archer actress \n").query == "Corliss Archer actress"


class TestHotpotQAEvaluation(MethodosTestCase):
    def test_from_argv_parses_cli_arguments(self) -> None:
        evaluation = HotpotQAEvaluation.from_argv(
            ["--graph-id", "g", "--n", "3", "--seed", "7", "--model", "m", "--results-dir", "out"]
        )
        assert (evaluation.graph_id, evaluation.n, evaluation.seed, evaluation.model) == (
            "g",
            3,
            7,
            "m",
        )
        assert evaluation.results_dir == Path("out")

    def test_from_argv_defaults(self) -> None:
        evaluation = HotpotQAEvaluation.from_argv([])
        assert (evaluation.graph_id, evaluation.n, evaluation.seed, evaluation.model) == (
            None,
            200,
            0,
            "gpt-4o-mini",
        )
        assert evaluation.results_dir == DEFAULT_RESULTS_DIR

    async def test_run_one_scores_answer_without_graph(self) -> None:
        llm = CannedLLM("Answer: Paris")
        result = await HotpotQAEvaluation.run_one(
            question="Capital of France?",
            task_id="1",
            expected="Paris",
            agents=EvaluationAgents(llm=llm, search=EchoSearch()),
            graph=None,
        )
        assert result.predicted_answer == "Paris"
        assert (result.em, result.f1, result.with_pg) == (1.0, 1.0, False)
        assert llm.calls == 1

    async def test_run_one_takes_answer_after_last_marker(self) -> None:
        llm = CannedLLM("Thought: both films are American\nANSWER: yes")
        result = await HotpotQAEvaluation.run_one(
            question="Are both films American?",
            task_id="1",
            expected="yes",
            agents=EvaluationAgents(llm=llm, search=EchoSearch()),
            graph=None,
        )
        assert result.predicted_answer == "yes"
        assert result.em == 1.0

    async def test_run_one_searches_and_shows_observations_to_the_solver(self) -> None:
        llm = ScriptedRepliesLLM(
            "Thought: I need the capital.\nSearch: capital of France",
            "Thought: the passage names it.\nAnswer: Paris",
        )
        search = RecordingSearch()
        result = await HotpotQAEvaluation.run_one(
            question="Capital of France?",
            task_id="1",
            expected="Paris",
            agents=EvaluationAgents(llm=llm, search=search),
            graph=None,
        )
        assert search.queries == ["capital of France"]
        assert "passage about capital of France" not in llm.prompts[0]
        assert "Search: capital of France" in llm.prompts[1]
        assert "Observation: passage about capital of France" in llm.prompts[1]
        assert llm.prompts[1].rstrip().endswith("Question: Capital of France?")
        assert result.predicted_answer == "Paris"

    async def test_run_one_searches_the_whole_reply_without_a_marker(self) -> None:
        search = RecordingSearch()
        await HotpotQAEvaluation.run_one(
            question="Capital of France?",
            task_id="1",
            expected="Paris",
            agents=EvaluationAgents(llm=CannedLLM("France"), search=search),
            graph=None,
        )
        assert search.queries == ["France"] * 4

    async def test_run_one_gives_up_after_max_steps(self) -> None:
        llm = CannedLLM("search France")
        result = await HotpotQAEvaluation.run_one(
            question="Capital of France?",
            task_id="1",
            expected="Paris",
            agents=EvaluationAgents(llm=llm, search=EchoSearch()),
            graph=None,
        )
        assert result.predicted_answer == ""
        assert result.em == 0.0
        assert llm.calls == 4

    def test_agents_build_adapter_only_with_graph(self) -> None:
        agents = EvaluationAgents(llm=CannedLLM(""), search=EchoSearch())
        solver = agents.solver()
        graph = ProceduralGraph(id="g", nodes={"start": Node(id="start")}, terminal_ids={"start"})
        assert agents.adapter(solver, None) is None
        assert agents.adapter(solver, graph) is not None

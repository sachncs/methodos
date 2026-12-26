"""End-to-end HotpotQA harness run on the bundled fixture with a fake LLM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar

import pytest

from eval.hotpotqa.compare import CompareCommand
from eval.hotpotqa.records import GitRevision, RunDirectory, RunMode, TaskIdDigest
from eval.hotpotqa.run import HotpotQAEvaluation
from eval.hotpotqa.tasks import HotpotQADataset
from methodos.domain.schema import Attribute, Edge, Node, ProceduralGraph, Relation
from methodos.storage import StorageSettings
from tests.eval.support import EvalTestCase, FixtureLLM


class TestFixturePipeline(EvalTestCase):
    GRAPH_ID: ClassVar[str] = "hotpotqa-fixture"

    @pytest.fixture
    def gold(self, fixture_dataset: HotpotQADataset) -> dict[str, str]:
        """Return question to gold answer for every fixture task."""
        tasks = HotpotQADataset.load_tasks(path=fixture_dataset.path)
        return {task.question: task.answer for task in tasks}

    @pytest.fixture
    def llm(self, gold: dict[str, str]) -> FixtureLLM:
        """Return a fake LLM that answers two of six questions without guidance.

        Without guidance: two exact answers, one partially overlapping
        answer and three wrong answers. With guidance: every answer exact.
        """
        questions = list(gold)
        baseline = {
            questions[0]: gold[questions[0]],
            questions[1]: gold[questions[1]],
            questions[2]: "Philip Dick",
        }
        return FixtureLLM(gold=gold, baseline=baseline)

    @pytest.fixture
    async def stored_graph(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> ProceduralGraph:
        """Save a two-step graph to a temporary filesystem repository."""
        monkeypatch.setenv("PGRAPH_BACKEND", "filesystem")
        monkeypatch.setenv("PGRAPH_HOME", str(tmp_path / "home"))
        graph = ProceduralGraph(
            id=self.GRAPH_ID,
            revision=3,
            nodes={"search": Node(id="search"), "answer": Node(id="answer")},
            edges=[
                Edge(
                    src="search",
                    dst="answer",
                    relation=Relation.LEADS_TO,
                    attribute=Attribute(
                        condition="both entities found",
                        guidance="answer from the two passages",
                        pitfalls="answering after one hop",
                    ),
                )
            ],
            terminal_ids={"answer"},
            metadata={"evolved_rounds": 2},
        )
        repo = StorageSettings.from_env().open()
        await repo.initialize()
        await repo.save_graph(graph)
        await repo.close()
        return graph

    async def test_writes_paired_runs_with_manifests(
        self,
        fixture_dataset: HotpotQADataset,
        results_dir: Path,
        llm: FixtureLLM,
        stored_graph: ProceduralGraph,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        evaluation = HotpotQAEvaluation(
            graph_id=self.GRAPH_ID,
            n=6,
            seed=1,
            model="fake-model",
            dataset=fixture_dataset,
            results_dir=results_dir,
            llm=llm,
            git=GitRevision(directory=results_dir.parent),
        )
        baseline_dir, guided_dir = await evaluation.execute()

        baseline = RunDirectory.load(baseline_dir)
        guided = RunDirectory.load(guided_dir)
        assert baseline.manifest.mode is RunMode.BASELINE
        assert guided.manifest.mode is RunMode.GRAPH_GUIDED
        assert baseline.manifest.task_ids_sha256 == guided.manifest.task_ids_sha256
        assert baseline.manifest.task_ids_sha256 == TaskIdDigest.of(
            f"fixture-0{index}" for index in range(1, 7)
        )
        assert [r.task_id for r in baseline.results] == [r.task_id for r in guided.results]
        assert baseline.manifest.dataset_split == "fixture"
        assert baseline.manifest.git_commit == "unknown"
        assert baseline.manifest.guidance["graph_id"] is None
        assert baseline.manifest.evolution is None
        assert guided.manifest.guidance["graph_id"] == self.GRAPH_ID
        assert guided.manifest.guidance["graph_revision"] == 3
        assert guided.manifest.evolution == {
            "graph_revision": 3,
            "graph_metadata": {"evolved_rounds": 2},
        }

        baseline_summary = json.loads((baseline_dir / "summary.json").read_text())
        assert baseline_summary["em"] == pytest.approx(2 / 6)
        assert baseline_summary["f1"] == pytest.approx((2 + 0.8) / 6)
        guided_summary = json.loads((guided_dir / "summary.json").read_text())
        assert (guided_summary["em"], guided_summary["f1"]) == (1.0, 1.0)
        assert all(result.with_pg for result in guided.results)
        assert llm.guidance_calls == 6
        assert llm.solver_calls == 12
        output = capsys.readouterr().out
        assert "HotpotQA eval (n=6, seed=1, model=fake-model)" in output
        assert "graph-guided  EM=1.0000  F1=1.0000" in output

    async def test_seed_changes_order_not_task_set(
        self, fixture_dataset: HotpotQADataset, results_dir: Path, llm: FixtureLLM
    ) -> None:
        orders = []
        for seed in (0, 1):
            evaluation = HotpotQAEvaluation(
                n=6, seed=seed, dataset=fixture_dataset, results_dir=results_dir, llm=llm
            )
            (directory,) = await evaluation.execute()
            orders.append([r.task_id for r in RunDirectory.load(directory).results])
        assert orders[0] != orders[1]
        assert sorted(orders[0]) == sorted(orders[1])

    async def test_missing_graph_runs_baseline_only(
        self,
        fixture_dataset: HotpotQADataset,
        results_dir: Path,
        llm: FixtureLLM,
        stored_graph: ProceduralGraph,
    ) -> None:
        evaluation = HotpotQAEvaluation(
            graph_id="no-such-graph",
            n=2,
            dataset=fixture_dataset,
            results_dir=results_dir,
            llm=llm,
        )
        directories = await evaluation.execute()
        assert len(directories) == 1
        assert RunDirectory.load(directories[0]).manifest.mode is RunMode.BASELINE
        assert llm.guidance_calls == 0

    async def test_multi_seed_runs_feed_the_comparison(
        self,
        fixture_dataset: HotpotQADataset,
        results_dir: Path,
        llm: FixtureLLM,
        stored_graph: ProceduralGraph,
    ) -> None:
        baseline_dirs: list[Path] = []
        guided_dirs: list[Path] = []
        for seed in (0, 1, 2):
            evaluation = HotpotQAEvaluation(
                graph_id=self.GRAPH_ID,
                n=6,
                seed=seed,
                dataset=fixture_dataset,
                results_dir=results_dir,
                llm=llm,
            )
            baseline_dir, guided_dir = await evaluation.execute()
            baseline_dirs.append(baseline_dir)
            guided_dirs.append(guided_dir)
        output = results_dir / "comparison"
        report = CompareCommand(
            baseline=tuple(baseline_dirs),
            treatment=tuple(guided_dirs),
            output=output,
            resamples=1000,
        ).execute()

        em, f1 = report.metrics
        assert em.delta == pytest.approx(4 / 6)
        assert f1.delta == pytest.approx(1 - 2.8 / 6)
        assert em.ci_low <= em.delta <= em.ci_high
        assert [seed.seed for seed in report.seeds] == [0, 1, 2]
        assert json.loads((output / "comparison.json").read_text())["task_count"] == 6

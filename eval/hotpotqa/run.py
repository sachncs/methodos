"""HotpotQA evaluation runner: paired baseline vs graph-guided runs with manifests."""

from __future__ import annotations

import argparse
import asyncio
import random
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import structlog

from eval.hotpotqa.records import (
    DEFAULT_RESULTS_DIR,
    GitRevision,
    RunDirectory,
    RunManifest,
    RunMode,
    RunRecord,
)
from eval.hotpotqa.scoring import AnswerScorer, EvalResult
from eval.hotpotqa.solver import EchoSearch, HotpotQASolver, ReactReply
from eval.hotpotqa.tasks import HotpotQADataset, HotpotQATask
from methodos import __version__
from methodos.adapter import AgentState, PGAdapter
from methodos.domain.schema import ProceduralGraph
from methodos.llm import LiteLLMClient, LLMClient
from methodos.logs import LoggingConfigurator
from methodos.storage import Repository, StorageSettings

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class EvaluationAgents:
    """Builds a fresh solver, and optionally a guided adapter, per question.

    Attributes:
        llm: LLM shared by the solver and the adapter.
        search: Async search backend handed to every solver.
    """

    llm: LLMClient
    search: Callable[[str], Awaitable[str]]

    SOLVER_MAX_STEPS: ClassVar[int] = 4
    GUIDANCE_HOPS: ClassVar[int] = 2
    TRAJECTORY_WINDOW: ClassVar[int] = 3

    def solver(self) -> HotpotQASolver:
        """Return a new four-step HotpotQA solver."""
        return HotpotQASolver(llm=self.llm, search=self.search, max_steps=self.SOLVER_MAX_STEPS)

    def adapter(self, solver: HotpotQASolver, graph: ProceduralGraph | None) -> PGAdapter | None:
        """Return a `PGAdapter` around `solver`, or `None` when there is no graph."""
        if graph is None:
            return None
        return PGAdapter(
            solver=solver,
            graph=graph,
            llm=self.llm,
            guidance_hops=self.GUIDANCE_HOPS,
            trajectory_window=self.TRAJECTORY_WINDOW,
        )

    @classmethod
    def guidance_config(cls, graph: ProceduralGraph | None) -> dict[str, Any]:
        """Return the guidance settings recorded in a run manifest.

        Args:
            graph: Graph used for guidance, or `None` for a baseline run.

        Returns:
            Graph id and revision plus the solver and adapter settings.
        """
        return {
            "graph_id": None if graph is None else graph.id,
            "graph_revision": None if graph is None else graph.revision,
            "guidance_hops": cls.GUIDANCE_HOPS if graph is not None else None,
            "trajectory_window": cls.TRAJECTORY_WINDOW if graph is not None else None,
            "solver_max_steps": cls.SOLVER_MAX_STEPS,
            "temperature": 0.0,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class HotpotQAEvaluation:
    """Paired baseline vs graph-guided evaluation over HotpotQA.

    Each call to `execute` writes one baseline run and, when a graph is
    loaded, one graph-guided run over the same tasks, each to its own
    `results_dir/<run_id>/` directory (see `eval.hotpotqa.records`).

    Attributes:
        graph_id: Optional graph id to load via `StorageSettings.from_env().open()`.
        n: Number of examples to evaluate.
        seed: RNG seed for shuffling the task order.
        model: litellm model identifier for the solver LLM.
        dataset: Where to store / find the HotpotQA JSONL.
        limit: Max examples to download on first run.
        search: Async search backend; the default echoes the query back.
        results_dir: Root directory for run directories.
        llm: LLM to use instead of `LiteLLMClient(model=model)`.
        git: Reads the commit recorded in manifests.
    """

    graph_id: str | None = None
    n: int = 200
    seed: int = 0
    model: str = "gpt-4o-mini"
    dataset: HotpotQADataset = field(default_factory=HotpotQADataset)
    limit: int = 500
    search: Callable[[str], Awaitable[str]] = field(default_factory=EchoSearch)
    results_dir: Path = DEFAULT_RESULTS_DIR
    llm: LLMClient | None = None
    git: GitRevision = field(default_factory=GitRevision)

    @classmethod
    def from_argv(cls, argv: Sequence[str] | None = None) -> HotpotQAEvaluation:
        """Build an evaluation from command-line arguments.

        Args:
            argv: Arguments to parse; `None` reads `sys.argv`.

        Returns:
            The configured evaluation.
        """
        parser = argparse.ArgumentParser(description="Run the HotpotQA evaluation.")
        parser.add_argument("--graph-id", default=None)
        parser.add_argument("--n", type=int, default=200)
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--model", default="gpt-4o-mini")
        parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
        arguments = parser.parse_args(argv)
        return cls(
            graph_id=arguments.graph_id,
            n=arguments.n,
            seed=arguments.seed,
            model=arguments.model,
            results_dir=arguments.results_dir,
        )

    @staticmethod
    async def run_one(
        *,
        question: str,
        task_id: str,
        expected: str,
        agents: EvaluationAgents,
        graph: ProceduralGraph | None,
    ) -> EvalResult:
        """Run one question with the given setup.

        Each reply without an `Answer:` marker is run through the solver's
        search backend, and the `(reply, observation)` pair is added to the
        trajectory the solver sees on its next step.

        Args:
            question: The HotpotQA question.
            task_id: Task id recorded in the result.
            expected: Gold answer.
            agents: Builds the solver and, with a graph, the adapter.
            graph: Graph for guidance, or `None` for the baseline arm.

        Returns:
            The scored result.
        """
        solver = agents.solver()
        adapter = agents.adapter(solver, graph)
        trajectory: list[tuple[str, str]] = []
        predicted = ""
        for _ in range(solver.max_steps):
            if adapter is not None:
                action = await adapter.step(query=question, trajectory=trajectory)
            else:
                action = await solver.step(
                    AgentState(
                        query=question,
                        trajectory=tuple(trajectory),
                        context="",
                    )
                )
            reply = ReactReply.parse(action)
            if reply.answer is not None:
                predicted = reply.answer
                break
            observation = await solver.search(reply.query)
            trajectory.append((action, observation))
        return EvalResult(
            task_id=task_id,
            question=question,
            expected_answer=expected,
            predicted_answer=predicted,
            with_pg=adapter is not None,
            em=AnswerScorer.exact_match(predicted, expected),
            f1=AnswerScorer.token_f1(predicted, expected),
        )

    async def load_graph(self) -> ProceduralGraph | None:
        """Load the configured graph, or `None` when unset or missing."""
        if self.graph_id is None:
            return None
        repo: Repository = StorageSettings.from_env().open()
        await repo.initialize()
        try:
            return await repo.load_graph(self.graph_id)
        except FileNotFoundError:
            logger.warning("hotpotqa_graph_not_found", graph_id=self.graph_id)
            return None
        finally:
            await repo.close()

    def load_tasks(self) -> list[HotpotQATask]:
        """Return the first `n` tasks, shuffled with `seed`."""
        data_path = self.dataset.download_if_missing(limit=self.limit)
        tasks = list(HotpotQADataset.load_tasks(path=data_path, limit=self.n))
        random.Random(self.seed).shuffle(tasks)
        return tasks

    def record(
        self,
        *,
        mode: RunMode,
        tasks: Sequence[HotpotQATask],
        results: Sequence[EvalResult],
        graph: ProceduralGraph | None,
    ) -> RunRecord:
        """Build the run record for one arm.

        Args:
            mode: Baseline or graph-guided.
            tasks: Tasks evaluated, in order.
            results: Per-task results, in the same order.
            graph: Graph used for guidance, or `None` for the baseline arm.

        Returns:
            The record, ready for `RunDirectory.write`.
        """
        manifest = RunManifest.create(
            mode=mode,
            model=self.model,
            seed=self.seed,
            task_ids=[task.id for task in tasks],
            dataset_split=self.dataset.split,
            git=self.git.read(),
            package_version=__version__,
            guidance=EvaluationAgents.guidance_config(graph),
            evolution=(
                None
                if graph is None
                else {"graph_revision": graph.revision, "graph_metadata": dict(graph.metadata)}
            ),
        )
        return RunRecord(manifest=manifest, results=tuple(results))

    async def execute(self) -> tuple[Path, ...]:
        """Run the evaluation, write run directories and print EM/F1.

        Returns:
            The written run directories: the baseline run, then the
            graph-guided run when a graph was loaded.
        """
        graph = await self.load_graph()
        tasks = self.load_tasks()
        logger.info(
            "hotpotqa_eval_started", tasks=len(tasks), with_graph=graph is not None, seed=self.seed
        )
        agents = EvaluationAgents(
            llm=self.llm if self.llm is not None else LiteLLMClient(model=self.model),
            search=self.search,
        )
        baseline: list[EvalResult] = []
        guided: list[EvalResult] = []
        for task in tasks:
            baseline.append(
                await self.run_one(
                    question=task.question,
                    task_id=task.id,
                    expected=task.answer,
                    agents=agents,
                    graph=None,
                )
            )
            if graph is not None:
                guided.append(
                    await self.run_one(
                        question=task.question,
                        task_id=task.id,
                        expected=task.answer,
                        agents=agents,
                        graph=graph,
                    )
                )
        records = [self.record(mode=RunMode.BASELINE, tasks=tasks, results=baseline, graph=None)]
        if graph is not None:
            records.append(
                self.record(mode=RunMode.GRAPH_GUIDED, tasks=tasks, results=guided, graph=graph)
            )
        writer = RunDirectory(root=self.results_dir)
        directories = tuple(writer.write(record) for record in records)
        logger.info(
            "hotpotqa_eval_completed",
            tasks=len(tasks),
            runs=[str(directory) for directory in directories],
        )
        lines = [f"HotpotQA eval (n={len(tasks)}, seed={self.seed}, model={self.model})"]
        for record, directory in zip(records, directories, strict=True):
            summary = record.summary()
            lines.append(
                f"  {summary.mode.value:<13} EM={summary.em:.4f}  F1={summary.f1:.4f}  {directory}"
            )
        print("\n".join(lines))
        return directories

    def run(self) -> None:
        """CLI entry: `python -m eval.hotpotqa.run --graph-id X --n 200`."""
        LoggingConfigurator.from_env().configure()
        asyncio.run(self.execute())


if __name__ == "__main__":
    HotpotQAEvaluation.from_argv().run()

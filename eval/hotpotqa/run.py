"""HotpotQA evaluation runner: paired with-PG vs without-PG comparison."""

from __future__ import annotations

import argparse
import asyncio
import random
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field

import structlog

from eval.hotpotqa.solver import EchoSearch, HotpotQASolver
from eval.hotpotqa.tasks import HotpotQADataset
from methodos.adapter import AgentState, PGAdapter
from methodos.domain.schema import ProceduralGraph
from methodos.llm import LiteLLMClient, LLMClient
from methodos.logs import LoggingConfigurator
from methodos.storage import Repository, StorageSettings

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class EvalResult:
    """One result row."""

    task_id: str
    question: str
    expected_answer: str
    predicted_answer: str
    with_pg: bool
    em: float  # exact match
    f1: float  # token F1


@dataclass(frozen=True)
class EvalAggregates:
    """Aggregate EM and F1 across an evaluation set."""

    em: float
    f1: float
    n: int


class AnswerScorer:
    """SQuAD-style answer scoring: normalization, exact match and token F1."""

    @staticmethod
    def normalize(text: str) -> str:
        """Lowercase, strip, collapse whitespace, return single-spaced string."""
        return " ".join(text.lower().strip().split())

    @classmethod
    def exact_match(cls, predicted: str, gold: str) -> float:
        """Return 1.0 if normalized strings match, else 0.0."""
        return 1.0 if cls.normalize(predicted) == cls.normalize(gold) else 0.0

    @classmethod
    def token_f1(cls, predicted: str, gold: str) -> float:
        """Compute token-level F1 between predicted and gold strings."""
        predicted_tokens = cls.normalize(predicted).split()
        gold_tokens = cls.normalize(gold).split()
        if not predicted_tokens or not gold_tokens:
            return 0.0
        common: dict[str, int] = {}
        for token in predicted_tokens:
            common[token] = common.get(token, 0) + 1
        overlap = 0
        for token in gold_tokens:
            if common.get(token, 0) > 0:
                overlap += 1
                common[token] -= 1
        if overlap == 0:
            return 0.0
        precision = overlap / len(predicted_tokens)
        recall = overlap / len(gold_tokens)
        return 2 * precision * recall / (precision + recall)

    @staticmethod
    def aggregate(results: Sequence[EvalResult]) -> EvalAggregates:
        """Aggregate EM and F1 across `results`.

        Returns:
            Zero-valued aggregates if `results` is empty.
        """
        if not results:
            return EvalAggregates(em=0.0, f1=0.0, n=0)
        return EvalAggregates(
            em=sum(r.em for r in results) / len(results),
            f1=sum(r.f1 for r in results) / len(results),
            n=len(results),
        )


@dataclass(frozen=True, slots=True)
class EvaluationAgents:
    """Builds a fresh solver, and optionally a guided adapter, per question.

    Attributes:
        llm: LLM shared by the solver and the adapter.
        search: Async search backend handed to every solver.
    """

    llm: LLMClient
    search: Callable[[str], Awaitable[str]]

    def solver(self) -> HotpotQASolver:
        """Return a new four-step HotpotQA solver."""
        return HotpotQASolver(llm=self.llm, search=self.search, max_steps=4)

    def adapter(self, solver: HotpotQASolver, graph: ProceduralGraph | None) -> PGAdapter | None:
        """Return a `PGAdapter` around `solver`, or `None` when there is no graph."""
        if graph is None:
            return None
        return PGAdapter(solver=solver, graph=graph, llm=self.llm)


@dataclass(frozen=True, slots=True, kw_only=True)
class HotpotQAEvaluation:
    """Paired with-PG vs without-PG evaluation over HotpotQA.

    Attributes:
        graph_id: Optional graph id to load via `StorageSettings.from_env().open()`.
        n: Number of examples to evaluate.
        seed: RNG seed for shuffling the task order.
        model: litellm model identifier for the solver LLM.
        dataset: Where to store / find the HotpotQA JSONL.
        limit: Max examples to download on first run.
        search: Async search backend; the default echoes the query back.
    """

    graph_id: str | None = None
    n: int = 200
    seed: int = 0
    model: str = "gpt-4o-mini"
    dataset: HotpotQADataset = field(default_factory=HotpotQADataset)
    limit: int = 500
    search: Callable[[str], Awaitable[str]] = field(default_factory=EchoSearch)

    @classmethod
    def from_argv(cls, argv: Sequence[str] | None = None) -> HotpotQAEvaluation:
        """Build an evaluation from command-line arguments.

        Args:
            argv: Arguments to parse; `None` reads `sys.argv`.

        Returns:
            The configured evaluation.
        """
        parser = argparse.ArgumentParser()
        parser.add_argument("--graph-id", default=None)
        parser.add_argument("--n", type=int, default=200)
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--model", default="gpt-4o-mini")
        arguments = parser.parse_args(argv)
        return cls(
            graph_id=arguments.graph_id,
            n=arguments.n,
            seed=arguments.seed,
            model=arguments.model,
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
        """Run one question with the given setup. Returns one EvalResult."""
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
            if "ANSWER:" in action.upper():
                predicted = action.split(":", 1)[1].strip() if ":" in action else action
                break
            trajectory.append((action, ""))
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
        repo: Repository = StorageSettings.from_env().open()
        if self.graph_id is None:
            return None
        try:
            return await repo.load_graph(self.graph_id)
        except FileNotFoundError:
            logger.warning("hotpotqa_graph_not_found", graph_id=self.graph_id)
            return None

    async def execute(self) -> None:
        """Run the paired evaluation and print EM/F1 for both arms and their delta."""
        graph = await self.load_graph()

        data_path = self.dataset.download_if_missing(limit=self.limit)
        tasks = list(HotpotQADataset.load_tasks(path=data_path, limit=self.n))
        rng = random.Random(self.seed)
        rng.shuffle(tasks)
        logger.info("hotpotqa_eval_started", tasks=len(tasks), with_graph=graph is not None)

        agents = EvaluationAgents(llm=LiteLLMClient(model=self.model), search=self.search)

        with_results: list[EvalResult] = []
        without_results: list[EvalResult] = []

        for task in tasks:
            with_results.append(
                await self.run_one(
                    question=task.question,
                    task_id=task.id,
                    expected=task.answer,
                    agents=agents,
                    graph=graph,
                )
            )
            without_results.append(
                await self.run_one(
                    question=task.question,
                    task_id=task.id,
                    expected=task.answer,
                    agents=agents,
                    graph=None,
                )
            )

        with_agg = AnswerScorer.aggregate(with_results)
        without_agg = AnswerScorer.aggregate(without_results)
        logger.info(
            "hotpotqa_eval_completed",
            tasks=len(tasks),
            with_pg_em=with_agg.em,
            without_pg_em=without_agg.em,
        )
        print(
            f"HotpotQA eval (n={len(tasks)})\n"
            f"  with PG:    EM={with_agg.em:.4f}  F1={with_agg.f1:.4f}\n"
            f"  without PG: EM={without_agg.em:.4f}  F1={without_agg.f1:.4f}\n"
            f"  delta:      EM={with_agg.em - without_agg.em:+.4f}  "
            f"F1={with_agg.f1 - without_agg.f1:+.4f}\n"
        )

    def run(self) -> None:
        """CLI entry: `python -m eval.hotpotqa.run --graph-id X --n 200`."""
        LoggingConfigurator.from_env().configure()
        asyncio.run(self.execute())


if __name__ == "__main__":
    HotpotQAEvaluation.from_argv().run()

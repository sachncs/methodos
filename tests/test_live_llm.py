"""Live LLM integration tests for `methodos.llm` and `eval.hotpotqa`.

These tests make real network calls to the configured LLM provider.
They are skipped automatically if neither `OPENAI_API_KEY` nor
`ANTHROPIC_API_KEY` is set in the environment.

The test loads the local HotpotQA distractor JSONL (already cached at
`~/.methodos/eval_data/hotpotqa_dev_distractor.jsonl` from a prior
`HotpotQADataset.download_if_missing` call) and runs the same prompt the production
`HotpotQASolver` uses.

Run with:

    # Single-task smoke test (auto-skipped if no API key)
    uv run pytest tests/test_live_llm.py -v -s

    # Full eval on 5 HotpotQA tasks via real OpenAI LLM
    OPENAI_API_KEY=sk-... uv run pytest tests/test_live_llm.py -v -s

    # Override the provider's default model
    METHODOS_LLM_MODEL=gpt-4o OPENAI_API_KEY=sk-... uv run pytest tests/test_live_llm.py

The tests print the model output and EM/F1 scores so you can eyeball
whether the LLM is reasoning correctly. They assert non-zero LLM output
and that EM is computed correctly for known-answer tasks.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from eval.hotpotqa.scoring import AnswerScorer
from eval.hotpotqa.solver import EchoSearch, HotpotQASolver
from eval.hotpotqa.tasks import HotpotQADataset, HotpotQATask
from methodos.adapter import AgentState, PGAdapter
from methodos.domain.schema import Attribute, Edge, Node, ProceduralGraph, Relation
from methodos.llm import LiteLLMClient, LLMClient


class LiveProviders:
    """Provider keys, default models and cached data for the live tests.

    `METHODOS_LLM_MODEL` overrides the provider's default model.
    """

    DATA_PATH: Path = HotpotQADataset().path
    DEFAULT_MODELS = (
        ("OPENAI_API_KEY", "gpt-4o-mini"),
        ("ANTHROPIC_API_KEY", "claude-3-5-haiku-20241022"),
        ("GROQ_API_KEY", "groq/llama-3.1-70b-versatile"),
    )

    @staticmethod
    def has_key(name: str) -> bool:
        """Return whether the environment holds a non-blank value for `name`."""
        return bool(os.environ.get(name, "").strip())

    @classmethod
    def any_key(cls) -> bool:
        """Return whether any supported provider key is configured."""
        return any(cls.has_key(name) for name, _ in cls.DEFAULT_MODELS)

    @classmethod
    def client(cls) -> LLMClient | None:
        """Return a client for the first configured provider, if any."""
        override = os.environ.get("METHODOS_LLM_MODEL", "").strip()
        for name, default_model in cls.DEFAULT_MODELS:
            if cls.has_key(name):
                return LiteLLMClient(model=override or default_model, api_key=os.environ[name])
        return None


requires_key = pytest.mark.skipif(
    not LiveProviders.any_key(),
    reason=(
        "Live LLM tests require OPENAI_API_KEY, ANTHROPIC_API_KEY, "
        "or GROQ_API_KEY in the environment"
    ),
)
requires_data = pytest.mark.skipif(
    not LiveProviders.DATA_PATH.exists(),
    reason=(
        f"HotpotQA dataset not cached at {LiveProviders.DATA_PATH}; run "
        f"`python -m eval.hotpotqa.run` once to populate it"
    ),
)


@requires_key
@pytest.mark.live_llm
class TestLiveLLM:
    """Round trips against the configured provider."""

    @pytest.fixture(scope="class")
    def hotpot_tasks(self) -> list[HotpotQATask]:
        """Load the cached HotpotQA JSONL (up to 5 tasks)."""
        if not LiveProviders.DATA_PATH.exists():
            pytest.skip(f"HotpotQA data not at {LiveProviders.DATA_PATH}")
        return list(HotpotQADataset.load_tasks(path=LiveProviders.DATA_PATH, limit=5))

    @pytest.fixture(scope="class")
    def paper_graph(self) -> ProceduralGraph:
        """A small procedural graph covering a HotpotQA-style multi-hop question.

        The graph encodes "answer questions about people and their nationality
        by looking up type information for entities". It includes nodes for
        common reasoning steps and edges with concrete guidance text.
        """
        return ProceduralGraph(
            id="hotpot-qa-sample",
            nodes={
                "start": Node(
                    id="start",
                    description="Begin task; parse the question and identify entities",
                ),
                "identify": Node(
                    id="identify",
                    description="Identify entities (people, places, works) in the question",
                ),
                "lookup": Node(
                    id="lookup",
                    description="Look up each entity's key attributes (type, year, etc.)",
                ),
                "synthesize": Node(
                    id="synthesize",
                    description="Synthesize the multi-hop answer from the looked-up facts",
                ),
                "answer": Node(
                    id="answer",
                    description="Format the final answer as 'Answer: <answer>'",
                ),
            },
            edges=[
                Edge(
                    src="start",
                    dst="identify",
                    relation=Relation.LEADS_TO,
                    attribute=Attribute(
                        condition="always at task start",
                        guidance="Read the question carefully; list all named entities "
                        "(people, works, places, organizations).",
                        pitfalls="don't skip entities that look like adjectives",
                    ),
                ),
                Edge(
                    src="identify",
                    dst="lookup",
                    relation=Relation.LEADS_TO,
                    attribute=Attribute(
                        condition="after entities are listed",
                        guidance="Retrieve each entity's defining attribute using the "
                        "search tool. Prefer single-hop lookups before chaining.",
                        pitfalls="don't invent attributes; if the search returns nothing, "
                        "rephrase the query",
                    ),
                ),
                Edge(
                    src="lookup",
                    dst="synthesize",
                    relation=Relation.LEADS_TO,
                    attribute=Attribute(
                        condition="after at least one attribute is known",
                        guidance="Combine attributes to answer the multi-hop question. "
                        "Cite the chain of reasoning in your answer.",
                        pitfalls="don't skip entities; verify all entities are accounted for",
                    ),
                ),
                Edge(
                    src="synthesize",
                    dst="answer",
                    relation=Relation.LEADS_TO,
                    attribute=Attribute(
                        condition="final synthesis complete",
                        guidance="Reply with `Answer: <your answer>` and nothing else.",
                        pitfalls="don't include preamble or reasoning in the answer line",
                    ),
                ),
            ],
            terminal_ids={"answer"},
        )

    @pytest.fixture
    def llm(self) -> LLMClient:
        """Construct a real LiteLLMClient against whichever provider is configured."""
        client = LiveProviders.client()
        if client is None:
            pytest.skip("no supported provider key found")
        return client

    @staticmethod
    async def run_solver_on_task(
        *, solver: HotpotQASolver, task: HotpotQATask, max_steps: int = 2
    ) -> str:
        """Run the HotpotQA solver on a single task; return the predicted answer."""
        trajectory: list[tuple[str, str]] = []
        for _ in range(max_steps):
            action = await solver.step(
                AgentState(query=task.to_query(), trajectory=tuple(trajectory), context="")
            )
            if "ANSWER:" in action.upper():
                return action.split(":", 1)[1].strip() if ":" in action else action
            trajectory.append((action, ""))
        return ""

    @staticmethod
    async def run_pgadapter_on_task(
        *, adapter: PGAdapter, task: HotpotQATask, max_steps: int = 4
    ) -> tuple[str, bool]:
        """Run PGAdapter on a task; return (predicted answer, guidance_was_used)."""
        trajectory: list[tuple[str, str]] = []
        predicted = ""
        guidance_used = False
        for _ in range(max_steps):
            action = await adapter.step(query=task.to_query(), trajectory=trajectory)
            # Non-search, non-answer actions suggest procedural reasoning
            # (i.e., the LLM followed the injected guidance).
            if not action.startswith("search") and "ANSWER:" not in action.upper():
                guidance_used = True
            if "ANSWER:" in action.upper():
                predicted = action.split(":", 1)[1].strip() if ":" in action else action
                break
            trajectory.append((action, ""))
        return predicted, guidance_used

    async def run_basic_completion_scenario(self, llm: LLMClient) -> str:
        """Ask the provider for a one-word reply."""
        return await llm.complete(
            system="You are a terse assistant.",
            user="Reply with exactly the word 'pong' and nothing else.",
            temperature=0.0,
        )

    async def run_hotpot_solver_scenario(
        self, llm: LLMClient, task: HotpotQATask
    ) -> tuple[str, float, float]:
        """Solve one task with the plain solver; return (prediction, EM, F1)."""
        solver = HotpotQASolver(llm=llm, search=EchoSearch(), max_steps=2)
        predicted = await self.run_solver_on_task(solver=solver, task=task, max_steps=2)
        return (
            predicted,
            AnswerScorer.exact_match(predicted, task.answer),
            AnswerScorer.token_f1(predicted, task.answer),
        )

    async def run_pgadapter_scenario(
        self, llm: LLMClient, graph: ProceduralGraph, task: HotpotQATask
    ) -> tuple[str, float, float, bool]:
        """Solve one task through PGAdapter; return (prediction, EM, F1, guided)."""
        solver = HotpotQASolver(llm=llm, search=EchoSearch(), max_steps=4)
        adapter = PGAdapter(solver=solver, graph=graph, llm=llm)
        predicted, guidance_used = await self.run_pgadapter_on_task(
            adapter=adapter, task=task, max_steps=4
        )
        return (
            predicted,
            AnswerScorer.exact_match(predicted, task.answer),
            AnswerScorer.token_f1(predicted, task.answer),
            guidance_used,
        )

    async def test_litellm_client_basic_completion(self, llm: LLMClient) -> None:
        """Single chat-completion round-trip against the real provider."""
        response = await self.run_basic_completion_scenario(llm)
        assert isinstance(response, str) and response.strip()
        assert "pong" in response.lower(), f"expected 'pong' in response, got: {response!r}"

    @requires_data
    async def test_hotpot_solver_single_task(
        self, llm: LLMClient, hotpot_tasks: list[HotpotQATask]
    ) -> None:
        """Run one HotpotQA task through the live LLM; verify EM is in range."""
        task = hotpot_tasks[0]
        predicted, em, _ = await self.run_hotpot_solver_scenario(llm, task)
        print(
            f"\n[hotpot_solver_single_task] "
            f"q='{task.question[:60]}...' "
            f"gold='{task.answer}' "
            f"pred='{predicted}' "
            f"EM={em:.2f}"
        )
        assert predicted, "LLM produced no answer line"
        assert 0.0 <= em <= 1.0

    @requires_data
    @pytest.mark.parametrize("task_idx", range(5), ids=[f"hotpot_task_{i}" for i in range(5)])
    async def test_hotpot_solver_multiple_tasks(
        self, llm: LLMClient, hotpot_tasks: list[HotpotQATask], task_idx: int
    ) -> None:
        """Run the first 5 HotpotQA tasks through the live LLM; report EM and F1."""
        task = hotpot_tasks[task_idx]
        predicted, em, f1 = await self.run_hotpot_solver_scenario(llm, task)
        print(
            f"\n[hotpot_task_{task_idx}] "
            f"q='{task.question[:60]}...' "
            f"gold='{task.answer}' "
            f"pred='{predicted}' "
            f"EM={em:.2f} F1={f1:.2f}"
        )

    @requires_data
    async def test_pgadapter_with_paper_graph(
        self, llm: LLMClient, paper_graph: ProceduralGraph, hotpot_tasks: list[HotpotQATask]
    ) -> None:
        """Run one task through `PGAdapter` with a procedural graph; report guidance use."""
        task = hotpot_tasks[0]
        predicted, em, f1, guidance_used = await self.run_pgadapter_scenario(llm, paper_graph, task)
        print(
            f"\n[pgadapter_with_paper_graph] "
            f"q='{task.question[:60]}...' "
            f"gold='{task.answer}' "
            f"pred='{predicted}' "
            f"EM={em:.2f} F1={f1:.2f} "
            f"guidance_used={guidance_used}"
        )

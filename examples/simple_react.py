"""Minimal in-process PGAdapter usage with a live LLM.

Demonstrates the public API end-to-end using the real `LiteLLMClient`
backed by `litellm`. The local solver is a small Protocol-typed class
that uses the injected guidance context to choose actions.

Requires: `OPENAI_API_KEY` (or equivalent) in the environment.

Run with: `python examples/simple_react.py`
"""

from __future__ import annotations

import asyncio

from pydantic import BaseModel

from methodos.adapter import AgentState, PGAdapter, Solver
from methodos.domain.schema import (
    Attribute,
    Edge,
    Node,
    ProceduralGraph,
    Relation,
)
from methodos.llm import LiteLLMClient


class LocalAgent:
    """Minimal host agent that consults guidance context to choose the next action.

    Annotated as a `Solver` Protocol implementation so type checkers
    accept it in `PGAdapter(solver=...)`.

    Production hosts replace this with a real LLM-backed solver that
    inspects `state.context` (which contains the procedural guidance)
    when constructing its prompt.
    """

    async def step(self, state: AgentState) -> str:
        """Return the next action name; this demo always returns `search`."""
        return "search"


class LiveDemoLLM:
    """Demonstration LLM using LiteLLMClient under the hood.

    Annotated as an `LLMClient` Protocol implementation. The `complete`
    method delegates to the live LiteLLMClient (which requires a
    configured provider like OPENAI_API_KEY). This demonstrates wiring
    a Protocol-typed dependency around a real implementation.
    """

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        """Initialize the live LLM wrapper.

        Args:
            model: litellm model identifier.
        """
        self.client = LiteLLMClient(model=model)

    async def complete(
        self,
        *,
        system: str,
        user: str,
        json_schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
        budget_scope: str | None = None,
    ) -> str:
        """Delegate to the underlying LiteLLMClient.complete()."""
        return await self.client.complete(
            system=system,
            user=user,
            json_schema=json_schema,
            temperature=temperature,
            budget_scope=budget_scope,
        )

    async def close(self) -> None:
        """Close the underlying LiteLLMClient."""
        await self.client.close()


class SimpleReactExample:
    """Steps a `PGAdapter` three times over a three-node graph with the live LLM."""

    async def execute(self) -> None:
        """Run the example end-to-end (requires `OPENAI_API_KEY`)."""
        graph = ProceduralGraph(
            id="example",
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
                        pitfalls="don't search with the full question",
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

        adapter = PGAdapter(
            solver=LocalAgent(),
            graph=graph,
            llm=LiveDemoLLM(),
        )
        trajectory: list[tuple[str, str]] = []
        for _ in range(3):
            action = await adapter.step(
                query="What is the capital of France?",
                trajectory=trajectory,
            )
            trajectory.append((action, ""))

    def run(self) -> None:
        """Run the example."""
        asyncio.run(self.execute())


if __name__ == "__main__":
    SimpleReactExample().run()

"""Procedural guidance generation (paper §3.2, Eq. 2).

`GuidancePrompt` renders a localized subgraph and the agent's recent
trajectory into the guidance prompt; `GuidanceGenerator` sends it to the LLM
and returns a concise situational paragraph that biases the solver's next
action without dictating it. The graph is frozen during inference.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import ClassVar

import structlog

from methodos.domain.schema import ProceduralGraph
from methodos.llm import LLMClient

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class GuidancePrompt:
    """The guidance prompt for one agent step.

    Attributes:
        graph: Localized subgraph (or the full graph as fallback).
        query: The user's original query.
        trajectory: Action/observation pairs so far, oldest first.
        window: Number of most recent pairs to include; non-negative.
    """

    SYSTEM_PROMPT: ClassVar[str] = """\
You translate a procedural subgraph into a brief situational hint for an \
LLM agent.

Given:
- The agent's recent trajectory (last few action/observation pairs).
- The user's original query.
- A local subgraph of admissible next procedures (with textual attributes).

Produce ONE concise guidance paragraph (under 120 words). The guidance must:
1. Identify what the agent is currently trying to accomplish, based on the \
trajectory.
2. List the admissible next procedures in priority order, citing their \
condition/guidance/pitfalls.
3. Warn about any pitfall from the subgraph that applies to the current \
trajectory context.
4. NEVER invent procedures not present in the subgraph.
5. NEVER dictate the exact action — the agent retains reasoning freedom.

Respond with the guidance paragraph only. No preamble, no JSON, no markdown.
"""

    graph: ProceduralGraph
    query: str
    trajectory: tuple[tuple[str, str], ...]
    window: int = 3

    def __post_init__(self) -> None:
        """Reject negative windows.

        Raises:
            ValueError: If `window` is negative.
        """
        if self.window < 0:
            raise ValueError(f"window must be non-negative, got {self.window}")

    def graph_text(self) -> str:
        """Serialize the subgraph into a token-efficient textual form.

        Returns:
            A header line, one line per node and one block per edge with its
            condition, guidance and pitfalls.
        """
        lines = [
            f"# Subgraph: {self.graph.id}",
            f"# Nodes ({len(self.graph.nodes)}):",
            *(
                f"  - {node_id}: {node.description or '(no description)'}"
                for node_id, node in self.graph.nodes.items()
            ),
            f"# Edges ({len(self.graph.edges)}):",
            *(
                f"  - {edge.src} --{edge.relation.value}--> {edge.dst}\n"
                f"      condition: {edge.attribute.condition or '(unconditional)'}\n"
                f"      guidance:   {edge.attribute.guidance}\n"
                f"      pitfalls:   {edge.attribute.pitfalls}"
                for edge in self.graph.edges
            ),
        ]
        return "\n".join(lines)

    def trajectory_text(self) -> str:
        """Format the last `window` action/observation pairs.

        Returns:
            Numbered ACTION/OBS lines, or `(no prior actions)` when empty.
        """
        recent = self.trajectory[-self.window :] if self.window > 0 else ()
        if not recent:
            return "(no prior actions)"
        lines: list[str] = []
        for index, (action, observation) in enumerate(recent, start=1):
            lines.append(f"Step {index}: ACTION: {action}")
            lines.append(f"         OBS:    {observation}")
        return "\n".join(lines)

    def user_prompt(self) -> str:
        """Return the user message: query, recent trajectory, then the subgraph."""
        return (
            f"# Original Query\n{self.query}\n\n"
            f"# Recent Trajectory\n{self.trajectory_text()}\n\n"
            f"{self.graph_text()}"
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class GuidanceGenerator:
    """Computes the guidance paragraph `g_t` with an LLM.

    Localization is the caller's job (`ActionMatcher` and
    `NeighborhoodExtractor`); the graph passed to `generate` is already the
    subgraph to describe.

    Attributes:
        llm: Backend that writes the guidance.
        window: Number of recent trajectory steps to include in the prompt.
    """

    llm: LLMClient
    window: int = 3

    async def generate(
        self,
        *,
        graph: ProceduralGraph,
        query: str,
        trajectory: Iterable[tuple[str, str]],
        budget_scope: str | None = None,
    ) -> str:
        """Return the guidance paragraph for the current step.

        Args:
            graph: Localized subgraph.
            query: The user's original query.
            trajectory: Action/observation pairs so far, oldest first.
            budget_scope: Token-budget scope; omitted from the LLM call when
                `None` so clients without budgets keep working.

        Returns:
            The LLM's guidance text.

        Raises:
            ValueError: If `window` is negative.
        """
        prompt = GuidancePrompt(
            graph=graph, query=query, trajectory=tuple(trajectory), window=self.window
        )
        if budget_scope is None:
            response = await self.llm.complete(
                system=GuidancePrompt.SYSTEM_PROMPT,
                user=prompt.user_prompt(),
                temperature=0.0,
            )
        else:
            response = await self.llm.complete(
                system=GuidancePrompt.SYSTEM_PROMPT,
                user=prompt.user_prompt(),
                temperature=0.0,
                budget_scope=budget_scope,
            )
        logger.debug("guidance_generated", graph_id=graph.id, chars=len(response))
        return response


__all__ = ["GuidanceGenerator", "GuidancePrompt"]

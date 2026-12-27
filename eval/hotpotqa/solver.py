"""HotpotQA ReAct-style solver.

Minimal implementation: calls an LLM to produce a thought/action/answer
sequence. A reply that ends in `Search: <query>` (or has no `Answer:`
marker) is run through the `search` callback, and the observation is shown
to the model on the next step. methodos guidance is injected through
`state.context`.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import ClassVar

import structlog

from methodos.adapter import AgentState
from methodos.llm import LLMClient

logger = structlog.get_logger(__name__)


REACT_PROMPT: str = """\
You are an agent answering multi-hop questions. To look something up, end your \
response with "Search: <query>"; the result comes back as an observation. End \
your response with "Answer: <answer>" when you have the final answer; put only \
the short answer on that line.

{context}

{trajectory}

Question: {query}
"""


@dataclass(frozen=True, slots=True)
class ReactReply:
    """One solver reply, split into a final answer or a search query.

    Attributes:
        answer: First non-empty line after the last case-insensitive
            `Answer:` marker, or `None` when the reply has no such marker.
            Explanations a model adds after the answer are not part of it.
        query: First non-empty line after the last case-insensitive
            `Search:` marker, or the whole stripped reply when it has none.
    """

    answer: str | None
    query: str

    ANSWER_MARKER: ClassVar[re.Pattern[str]] = re.compile(r"answer:", re.IGNORECASE)
    SEARCH_MARKER: ClassVar[re.Pattern[str]] = re.compile(r"search:", re.IGNORECASE)

    @classmethod
    def parse(cls, text: str) -> ReactReply:
        """Parse one solver reply.

        Colons in the reasoning before a marker are ignored, because only
        the text after the last marker is taken, and only its first
        non-empty line, so trailing explanation does not leak into the
        answer or the search query.

        Args:
            text: The raw solver reply.

        Returns:
            The parsed reply.
        """
        answers = cls.ANSWER_MARKER.split(text)
        answer = cls.first_line(answers[-1]) if len(answers) > 1 else None
        searches = cls.SEARCH_MARKER.split(text)
        query = cls.first_line(searches[-1]) if len(searches) > 1 else text.strip()
        return cls(answer=answer, query=query)

    @staticmethod
    def first_line(text: str) -> str:
        """Return the first non-empty line of `text`, stripped.

        Args:
            text: Text following a marker.

        Returns:
            That line, or the empty string when every line is blank.
        """
        return next((line.strip() for line in text.splitlines() if line.strip()), "")


class HotpotQASolver:
    """ReAct-style solver that consults an LLM and delegates search to a callback.

    Args:
        llm: any `LLMClient` (e.g. `LiteLLMClient`).
        search: async callable taking a query string and returning a snippet.
        max_steps: maximum ReAct iterations per question.
    """

    def __init__(
        self,
        *,
        llm: LLMClient,
        search: Callable[[str], Awaitable[str]],
        max_steps: int = 8,
    ) -> None:
        """Initialize the ReAct solver.

        Args:
            llm: LLM backend for thought/action text generation.
            search: Async search callable taking a query string.
            max_steps: Maximum ReAct iterations per question.
        """
        self.llm = llm
        self.search = search
        self.max_steps = max_steps

    async def step(self, state: AgentState) -> str:
        """Produce one ReAct step as a string action.

        The action ends in either a search query (the caller runs it through
        `search` and passes the observation back in `state.trajectory`) or an
        `Answer:` line.

        Args:
            state: Query, earlier `(action, observation)` steps and guidance.

        Returns:
            The stripped model reply.
        """
        prompt = REACT_PROMPT.format(
            context=state.context,
            trajectory=self.render_trajectory(state.trajectory),
            query=state.query,
        )
        response = await self.llm.complete(system="", user=prompt, temperature=0.0)
        logger.debug("hotpotqa_solver_response", response=response[:200])
        return response.strip()

    @staticmethod
    def render_trajectory(trajectory: tuple[tuple[str, str], ...]) -> str:
        """Render earlier steps for the prompt.

        Args:
            trajectory: `(action, observation)` pairs, oldest first.

        Returns:
            One `Action:`/`Observation:` block per step, or an empty string
            when there are no earlier steps.
        """
        if not trajectory:
            return ""
        steps = [
            f"Action: {action}\nObservation: {observation}" for action, observation in trajectory
        ]
        return "Previous steps:\n" + "\n\n".join(steps)


class EchoSearch:
    """Default test-only search backend that echoes the query back.

    Production deployments replace this with a real backend (e.g.,
    Wikipedia API, BM25 index). The default echoes the query back so the
    eval harness can run without external services.
    """

    async def __call__(self, query: str) -> str:
        """Return a no-results snippet naming `query`.

        Args:
            query: The search query.

        Returns:
            A placeholder observation string.
        """
        return f"(no results for: {query})"

"""HotpotQA ReAct-style solver.

Minimal implementation: calls an LLM to produce a thought/action/answer
sequence. The host wires the actual search backend via the `search`
callback. methodos guidance is injected through `state.context`.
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
You are an agent answering multi-hop questions. Use the search tool to find \
information. End your response with "Answer: <answer>" when you have the final \
answer.

{context}

Question: {query}
"""


@dataclass(frozen=True, slots=True)
class ReactReply:
    """One solver reply, split into its final answer if it has one.

    Attributes:
        answer: Text after the last case-insensitive `Answer:` marker, or
            `None` when the reply has no such marker.
    """

    answer: str | None

    ANSWER_MARKER: ClassVar[re.Pattern[str]] = re.compile(r"answer:", re.IGNORECASE)

    @classmethod
    def parse(cls, text: str) -> ReactReply:
        """Parse one solver reply.

        Colons in the reasoning before the marker are ignored, because only
        the text after the last marker is taken.

        Args:
            text: The raw solver reply.

        Returns:
            The parsed reply.
        """
        parts = cls.ANSWER_MARKER.split(text)
        if len(parts) == 1:
            return cls(answer=None)
        return cls(answer=parts[-1].strip())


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

        The action is one of: a search query (then the caller is expected
        to provide an observation in the next iteration), or an ANSWER line.
        """
        prompt = REACT_PROMPT.format(context=state.context, query=state.query)
        response = await self.llm.complete(system="", user=prompt, temperature=0.0)
        logger.debug("hotpotqa_solver_response", response=response[:200])
        return response.strip()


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

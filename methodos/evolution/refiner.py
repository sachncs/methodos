"""The LLM refiner that proposes graph edits from rollout traces (Algorithm 1)."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import structlog
from pydantic import TypeAdapter, ValidationError

from methodos.domain.edits import Edit
from methodos.domain.schema import ProceduralGraph
from methodos.domain.text import TokenTail
from methodos.evolution.memory import Rejection
from methodos.llm import LLMClient
from methodos.storage import Trajectory

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class TraceTail:
    """Renders trajectories and keeps the end of the text (`Tail_{L_max}`).

    Attributes:
        max_tokens: Token budget; zero or less renders nothing.
    """

    max_tokens: int

    def render(self, traces: Iterable[Trajectory]) -> str:
        """Concatenate `traces` and keep the last `max_tokens` tokens.

        Args:
            traces: Trajectories, oldest first.

        Returns:
            The tail of the rendered traces.
        """
        if self.max_tokens <= 0:
            return ""
        chunks: list[str] = []
        for trace in traces:
            chunks.append(f"# Task: {trace.task.query} | score: {trace.score}\n")
            chunks.extend(
                f"  A: {action}\n  O: {observation}\n" for action, observation in trace.steps
            )
        return TokenTail(max_tokens=self.max_tokens).truncate("\n".join(chunks))


@dataclass(frozen=True, slots=True, kw_only=True)
class RefinerResponseParser:
    """Turns the refiner's raw reply into validated edits.

    Markdown fences are stripped; a reply that is not a JSON array yields no
    edits, and items that do not validate as an `Edit` are dropped.
    """

    EDIT_ADAPTER: ClassVar[TypeAdapter[Edit]] = TypeAdapter(Edit)

    def parse(self, raw: str) -> list[Edit]:
        """Return the valid edits in `raw`.

        Args:
            raw: The refiner LLM's reply.

        Returns:
            The edits in reply order.
        """
        edits: list[Edit] = []
        for item in self.items(raw):
            try:
                edits.append(self.EDIT_ADAPTER.validate_python(item))
            except ValidationError as exc:
                logger.warning(
                    "refiner_edit_dropped",
                    kind=item.get("kind"),
                    error_count=exc.error_count(),
                )
        return edits

    def items(self, raw: str) -> list[dict[str, Any]]:
        """Return the JSON objects of the array in `raw`, fences stripped.

        Args:
            raw: The refiner LLM's reply.

        Returns:
            The dict items; empty when the reply is not a JSON array.
        """
        text = raw.strip()
        if text.startswith("```"):
            first_newline = text.find("\n")
            if first_newline != -1:
                text = text[first_newline + 1 :]
            if text.endswith("```"):
                text = text[:-3]
        text = text.strip()
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            logger.warning("refiner_response_not_json", preview=text[:200])
            return []
        if not isinstance(payload, list):
            logger.warning("refiner_response_not_list", payload_type=type(payload).__name__)
            return []
        return [item for item in payload if isinstance(item, dict)]


@dataclass(frozen=True, slots=True, kw_only=True)
class Refiner:
    """Asks an LLM to propose edits that reduce future failures.

    Attributes:
        llm: Refiner backend.
        context_tokens: Token budget `L_max` for the trace tail in the prompt.
        parser: Converts the reply into edits.
    """

    DEFAULT_L_MAX_TOKENS: ClassVar[int] = 8000
    """Default `L_max`; the paper leaves the value unstated."""

    SYSTEM_PROMPT: ClassVar[str] = """\
You are a procedural-graph refiner. Given successful and failed execution \
traces of an agent on a task, propose edits to the procedural graph that \
will reduce future failures.

Allowed edit operations (return as a JSON array of these objects):
- {"kind": "add_node", "node": {"id": "<id>", "description": "<text>"}}
- {"kind": "delete_node", "node_id": "<id>"}
- {"kind": "add_edge", "edge": {"src": "<id>", "dst": "<id>",
  "relation": "leads_to|requires|replaces",
  "attribute": {"condition": "<text>|null", "guidance": "<text>", "pitfalls": "<text>"}}}
- {"kind": "delete_edge", "src": "<id>", "dst": "<id>"}
- {"kind": "update_attr", "src": "<id>", "dst": "<id>",
  "relation": "leads_to|requires|replaces",
  "attribute": {"condition": "<text>|null", "guidance": "<text>", "pitfalls": "<text>"}}

Use a null condition for an unconditional transition.

Deletions apply before additions: delete_edge removes every edge from src to \
dst whatever its relation, so re-add any transition between the same \
endpoints that should stay.

Constraints:
- All referenced nodes must exist (or be added in the same proposal).
- Every edge must reference real nodes.
- Edits must be minimal and targeted; do not propose large rewrites.
- The agent's reasoning freedom must be preserved.

Return ONLY the JSON array. No prose, no markdown fences.
"""

    llm: LLMClient
    context_tokens: int = DEFAULT_L_MAX_TOKENS
    parser: RefinerResponseParser = RefinerResponseParser()

    def user_prompt(
        self,
        graph: ProceduralGraph,
        traces: Sequence[Trajectory],
        rejected: Sequence[Rejection],
    ) -> str:
        """Return the refiner's user message.

        Args:
            graph: Current graph.
            traces: Diagnostic trajectories, oldest first.
            rejected: Rejection memory, oldest first.

        Returns:
            The graph JSON, the trace tail, the rejection history and the ask.
        """
        rejected_text = (
            "\n".join(rejection.render() for rejection in rejected) or "(no rejected edits yet)"
        )
        tail_text = TraceTail(max_tokens=self.context_tokens).render(traces)
        return (
            f"# Current graph (id={graph.id}, "
            f"{len(graph.nodes)} nodes, {len(graph.edges)} edges)\n"
            f"{graph.model_dump_json(indent=2)}\n\n"
            f"# Recent trajectories (newest at the end)\n{tail_text}\n\n"
            f"# Rejection history\n{rejected_text}\n\n"
            "Propose a JSON array of edits."
        )

    async def propose(
        self,
        *,
        graph: ProceduralGraph,
        traces: Sequence[Trajectory],
        rejected: Sequence[Rejection],
    ) -> list[Edit]:
        """Return the edits the LLM proposes for `graph`.

        Args:
            graph: Current graph.
            traces: Diagnostic trajectories, oldest first.
            rejected: Rejection memory, oldest first.

        Returns:
            The valid proposed edits; empty if the reply is unusable.
        """
        raw = await self.llm.complete(
            system=self.SYSTEM_PROMPT,
            user=self.user_prompt(graph, traces, rejected),
            temperature=0.0,
        )
        edits = self.parser.parse(raw)
        logger.info(
            "refiner_edits_proposed",
            graph_id=graph.id,
            trace_count=len(traces),
            rejection_count=len(rejected),
            edit_count=len(edits),
            kinds=[edit.kind for edit in edits],
        )
        return edits


__all__ = ["Refiner", "RefinerResponseParser", "TraceTail"]

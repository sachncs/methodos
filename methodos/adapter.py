"""`PGAdapter`: wraps a `Solver` with on-demand procedural guidance.

This module implements the runtime inference half of the paper (paper §3.2):
locate → extract → generate. The graph passed in is FROZEN for the
lifetime of the adapter; evolution produces a new graph + a new adapter.

Engineering notes:
- `AgentState` is a frozen slotted dataclass: hashable, immutable, low
  memory overhead. Solvers receive it as the only mutable surface.
- `Solver` is a `typing.Protocol` — any object with `async def step(state)`
  satisfying the signature is accepted. No ABCs.
- `GuidanceCache` is an LRU keyed by `(graph.id, last_action, last_obs)`.
- Public cache state is intentional so callers can inspect hit/miss behavior;
  implementation-only attributes follow the one-leading-underscore convention.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from methodos.domain.locality import ActionMatcher, NeighborhoodExtractor
from methodos.domain.schema import ProceduralGraph
from methodos.guidance import generate_guidance
from methodos.llm import LLMClient

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AgentState:
    """State passed to a Solver at each step.

    Attributes:
        query: the original user query, unchanged across the run.
        trajectory: ((action, observation), ...) tuples in order.
        context: pre-formatted context block the solver should include
            when constructing its prompt. methodos injects the procedural
            guidance here; hosts may append tool schemas or other context.
    """

    query: str
    trajectory: tuple[tuple[str, str], ...]
    context: str


@runtime_checkable
class Solver(Protocol):
    """Contract for the host agent's decision function."""

    async def step(self, state: AgentState) -> str:
        """Return the next action name given the current state."""
        ...


class GuidanceCache:
    """LRU cache for generated guidance.

    Keyed by `(graph_id, last_action, last_obs)`. Defaults to 256 entries
    with FIFO eviction on overflow.
    """

    def __init__(self, max_size: int = 256) -> None:
        """Initialize the cache.

        Args:
            max_size: Maximum number of entries; must be positive.
        """
        if max_size <= 0:
            raise ValueError(f"max_size must be positive, got {max_size}")
        self.max_size = max_size
        self.store: OrderedDict[tuple[str, str, str], str] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple[str, str, str]) -> str | None:
        """Return cached guidance or `None`; bump LRU position on hit."""
        if key not in self.store:
            self.misses += 1
            return None
        self.store.move_to_end(key)
        self.hits += 1
        return self.store[key]

    def put(self, key: tuple[str, str, str], value: str) -> None:
        """Insert; evict the least-recently-used entry if over capacity."""
        self.store[key] = value
        self.store.move_to_end(key)
        while len(self.store) > self.max_size:
            self.store.popitem(last=False)

    def clear(self) -> None:
        """Drop all entries (does not reset hit/miss counters)."""
        self.store.clear()

    def __len__(self) -> int:
        """Return the number of cached entries."""
        return len(self.store)


class PGAdapter:
    """Wrap a Solver with on-demand procedural guidance.

    Args:
        solver: any object satisfying the `Solver` Protocol.
        graph: the (frozen) procedural graph to navigate.
        llm: backend used to translate subgraphs into guidance paragraphs.
        guidance_hops: neighborhood radius (paper §3.2 default 2).
        trajectory_window: number of recent trajectory steps to include
            in the guidance prompt (default 3).
        cache: optional `GuidanceCache`; defaults to a 256-entry LRU.
    """

    def __init__(
        self,
        *,
        solver: Solver,
        graph: ProceduralGraph,
        llm: LLMClient,
        guidance_hops: int = 2,
        trajectory_window: int = 3,
        cache: GuidanceCache | None = None,
    ) -> None:
        """Initialize the adapter.

        Args:
            solver: Host agent's decision function.
            graph: Procedural graph to navigate.
            llm: Backend used to translate subgraphs into guidance.
            guidance_hops: Neighborhood radius (paper §3.2 default 2).
            trajectory_window: Number of recent trajectory steps to include
                in the guidance prompt (default 3).
            cache: Optional guidance cache; defaults to a 256-entry LRU.
        """
        if guidance_hops < 0:
            raise ValueError(f"guidance_hops must be non-negative, got {guidance_hops}")
        if trajectory_window < 0:
            raise ValueError(f"trajectory_window must be non-negative, got {trajectory_window}")
        self.solver = solver
        self.graph = graph
        self.llm = llm
        self.guidance_hops = guidance_hops
        self.trajectory_window = trajectory_window
        self.cache: GuidanceCache = cache if cache is not None else GuidanceCache()

    def cache_key(self, last_action: str, last_obs: str) -> tuple[str, str, str]:
        """Compute the cache key for a (last_action, last_obs) pair."""
        return (self.graph.id, last_action, last_obs)

    async def step(self, *, query: str, trajectory: list[tuple[str, str]]) -> str:
        """Run one agent step: guidance → solver.

        Implements paper Eq. 2: locate the active node via `ActionMatcher`,
        extract its h-hop neighborhood, generate the guidance paragraph
        (cached on `(graph_id, last_action, last_obs)`), then call the
        solver with an `AgentState` carrying the formatted context.
        """
        last_action, last_obs = self.tail_key(trajectory)
        node_id = ActionMatcher().match(last_action, self.graph.nodes)
        sub = (
            NeighborhoodExtractor(hops=self.guidance_hops).extract(self.graph, node_id)
            if node_id is not None
            else self.graph
        )

        key = self.cache_key(last_action, last_obs)
        cached = self.cache.get(key)
        if cached is not None:
            guidance = cached
        else:
            guidance = await generate_guidance(
                llm=self.llm,
                graph=sub,
                query=query,
                trajectory=trajectory,
                window=self.trajectory_window,
            )
            self.cache.put(key, guidance)

        state = AgentState(
            query=query,
            trajectory=tuple(trajectory),
            context=f"### PROCEDURAL GUIDANCE\n{guidance}",
        )
        action = await self.solver.step(state)
        logger.debug("PGAdapter step: action=%r", action)
        return action

    @staticmethod
    def tail_key(trajectory: list[tuple[str, str]]) -> tuple[str, str]:
        """Last (action, observation) pair; synthetic Start on empty."""
        if not trajectory:
            return ("Start", "")
        return trajectory[-1]


__all__ = [
    "AgentState",
    "GuidanceCache",
    "PGAdapter",
    "Solver",
]

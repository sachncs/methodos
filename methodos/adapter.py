"""`PGAdapter`: wraps a `Solver` with on-demand procedural guidance.

This module implements the runtime inference half of the paper (§3.2):
locate → extract → generate. The graph passed in is frozen for the lifetime
of the adapter; evolution produces a new graph and a new adapter.

`AgentState` is a frozen slotted dataclass and the only surface a solver
sees. `Solver` is a runtime-checkable `Protocol`: any object with
`async def step(state)` is accepted. `GuidanceCache` is an LRU keyed by
`GuidanceKey`, which holds every input of the guidance prompt: the graph id
and revision, the neighbourhood radius, the query, the last action (which
selects the subgraph) and the trajectory window. Its hit and miss counters are public.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import structlog

from methodos.domain.locality import ActionMatcher, NeighborhoodExtractor
from methodos.domain.schema import ProceduralGraph
from methodos.guidance import GuidanceGenerator
from methodos.llm import LLMClient

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class AgentState:
    """State passed to a Solver at each step.

    Attributes:
        query: The original user query, unchanged across the run.
        trajectory: `((action, observation), ...)` tuples in order.
        context: Pre-formatted context block the solver should include when
            constructing its prompt. methodos injects the procedural guidance
            here; hosts may append tool schemas or other context.
    """

    query: str
    trajectory: tuple[tuple[str, str], ...]
    context: str


@runtime_checkable
class Solver(Protocol):
    """Contract for the host agent's decision function."""

    async def step(self, state: AgentState) -> str:
        """Return the next action name given the current state.

        Args:
            state: Query, trajectory and guidance context for this step.

        Returns:
            The next action name.
        """
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class GuidanceKey:
    """Cache key covering every input of one guidance prompt.

    Attributes:
        graph_id: Id of the graph the guidance describes.
        revision: Revision of that graph, so a saved change misses the cache.
        hops: Neighbourhood radius used to extract the rendered subgraph.
        query: The user's original query.
        last_action: Most recent action, which selects the subgraph.
        window: The trajectory steps shown in the prompt, oldest first.
    """

    graph_id: str
    revision: int
    hops: int
    query: str
    last_action: str
    window: tuple[tuple[str, str], ...]


class GuidanceCache:
    """LRU cache for generated guidance.

    Keyed by `GuidanceKey`; the least recently used entry is evicted on
    overflow.

    Attributes:
        max_size: Capacity.
        store: Entries, least recently used first.
        hits: Number of `get` calls that found an entry.
        misses: Number of `get` calls that found none.
    """

    def __init__(self, max_size: int = 256) -> None:
        """Initialize the cache.

        Args:
            max_size: Maximum number of entries; must be positive.

        Raises:
            ValueError: If `max_size` is not positive.
        """
        if max_size <= 0:
            raise ValueError(f"max_size must be positive, got {max_size}")
        self.max_size = max_size
        self.store: OrderedDict[GuidanceKey, str] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: GuidanceKey) -> str | None:
        """Return cached guidance or `None`; a hit becomes most recently used.

        Args:
            key: Inputs of the guidance prompt.

        Returns:
            The cached guidance, or `None` on a miss.
        """
        if key not in self.store:
            self.misses += 1
            logger.debug(
                "guidance_cache_miss",
                graph_id=key.graph_id,
                last_action=key.last_action,
                misses=self.misses,
            )
            return None
        self.store.move_to_end(key)
        self.hits += 1
        logger.debug(
            "guidance_cache_hit", graph_id=key.graph_id, last_action=key.last_action, hits=self.hits
        )
        return self.store[key]

    def put(self, key: GuidanceKey, value: str) -> None:
        """Insert or replace an entry, evicting the least recently used on overflow.

        Args:
            key: Inputs of the guidance prompt.
            value: Guidance text.
        """
        self.store[key] = value
        self.store.move_to_end(key)
        while len(self.store) > self.max_size:
            self.store.popitem(last=False)
            logger.debug("guidance_cache_evicted", max_size=self.max_size)

    def clear(self) -> None:
        """Drop all entries (does not reset hit/miss counters)."""
        self.store.clear()
        logger.debug("guidance_cache_cleared")

    def __len__(self) -> int:
        """Return the number of cached entries."""
        return len(self.store)


class PGAdapter:
    """Wrap a Solver with on-demand procedural guidance.

    Attributes:
        solver: Host agent's decision function.
        graph: The frozen procedural graph to navigate.
        llm: Backend used to translate subgraphs into guidance paragraphs.
        guidance_hops: Neighbourhood radius.
        trajectory_window: Recent trajectory steps included in the prompt.
        cache: Guidance cache.
        matcher: Locates the active node from the last action.
        extractor: Extracts the active node's neighbourhood.
        generator: Writes the guidance paragraph.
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
            guidance_hops: Neighbourhood radius (paper §3.2 default 2).
            trajectory_window: Number of recent trajectory steps to include
                in the guidance prompt (default 3).
            cache: Optional guidance cache; defaults to a 256-entry LRU.

        Raises:
            ValueError: If `guidance_hops` or `trajectory_window` is negative.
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
        self.matcher = ActionMatcher()
        self.extractor = NeighborhoodExtractor(hops=guidance_hops)
        self.generator = GuidanceGenerator(llm=llm, window=trajectory_window)

    def cache_key(self, query: str, trajectory: list[tuple[str, str]]) -> GuidanceKey:
        """Return the cache key of the guidance prompt for this step.

        Args:
            query: The user's original query.
            trajectory: Action/observation pairs so far.

        Returns:
            The key over the graph id and revision, `guidance_hops`, the
            query, the last action and the last `trajectory_window` steps.
        """
        window = tuple(trajectory[-self.trajectory_window :]) if self.trajectory_window else ()
        return GuidanceKey(
            graph_id=self.graph.id,
            revision=self.graph.revision,
            hops=self.guidance_hops,
            query=query,
            last_action=self.last_action(trajectory),
            window=window,
        )

    def locate(self, last_action: str) -> ProceduralGraph:
        """Return the neighbourhood of the node matching `last_action`.

        Args:
            last_action: Most recent action, or `Start` before the first step.

        Returns:
            The h-hop neighbourhood, or the full graph when nothing matches.
        """
        node_id = self.matcher.match(last_action, self.graph.nodes)
        if node_id is None:
            return self.graph
        return self.extractor.extract(self.graph, node_id)

    async def step(self, *, query: str, trajectory: list[tuple[str, str]]) -> str:
        """Run one agent step: guidance, then the solver (paper Eq. 2).

        The guidance is cached on `GuidanceKey`, so a different query or
        trajectory window never reuses another prompt's guidance.

        Args:
            query: The user's original query.
            trajectory: Action/observation pairs so far.

        Returns:
            The solver's next action.
        """
        key = self.cache_key(query, trajectory)
        guidance = self.cache.get(key)
        if guidance is None:
            guidance = await self.generator.generate(
                graph=self.locate(key.last_action), query=query, trajectory=trajectory
            )
            self.cache.put(key, guidance)
        state = AgentState(
            query=query,
            trajectory=tuple(trajectory),
            context=f"### PROCEDURAL GUIDANCE\n{guidance}",
        )
        action = await self.solver.step(state)
        logger.debug(
            "adapter_step_completed",
            graph_id=self.graph.id,
            last_action=key.last_action,
            action=action,
        )
        return action

    @staticmethod
    def last_action(trajectory: list[tuple[str, str]]) -> str:
        """Return the most recent action; `Start` before the first step."""
        if not trajectory:
            return "Start"
        return trajectory[-1][0]


__all__ = ["AgentState", "GuidanceCache", "GuidanceKey", "PGAdapter", "Solver"]

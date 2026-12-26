"""Tests for `methodos.adapter` (PGAdapter, AgentState, Solver, GuidanceCache)."""

from __future__ import annotations

import dataclasses

import pytest
from structlog.testing import capture_logs

from methodos.adapter import (
    AgentState,
    GuidanceCache,
    GuidanceKey,
    PGAdapter,
    Solver,
)
from tests.conftest import (
    SampleGraphs,
    ScriptedLLM,
    SequenceSolver,
    StaticSolver,
)


class ProtocolSolver:
    """Structurally satisfies `Solver` without inheriting from it."""

    async def step(self, state: AgentState) -> str:
        del state
        return "ok"


class NoStepSolver:
    """Lacks `step`, so it does not satisfy `Solver`."""


class BoomSolver:
    """Solver that always raises."""

    async def step(self, state: AgentState) -> str:
        del state
        raise ValueError("kaboom")


class TestAgentState:
    """`AgentState` is frozen and slotted."""

    def test_construction(self) -> None:
        state = AgentState(
            query="q",
            trajectory=(("a", "o"),),
            context="ctx",
        )
        assert state.query == "q"
        assert state.trajectory == (("a", "o"),)
        assert state.context == "ctx"

    def test_is_frozen(self) -> None:
        state = AgentState(query="q", trajectory=(), context="")
        # Frozen dataclasses raise FrozenInstanceError on attribute assignment.
        assert dataclasses.is_dataclass(state)
        with pytest.raises(dataclasses.FrozenInstanceError):
            state.query = "modified"  # type: ignore[misc]

    def test_default_trajectory_is_empty_tuple(self) -> None:
        state = AgentState(query="q", trajectory=(), context="")
        assert state.trajectory == ()

    def test_is_hashable(self) -> None:
        """Frozen dataclasses are hashable; required for cache keys."""
        s1 = AgentState(query="q", trajectory=(("a", "b"),), context="c")
        s2 = AgentState(query="q", trajectory=(("a", "b"),), context="c")
        assert hash(s1) == hash(s2)


class TestSolverProtocol:
    """`Solver` is a runtime-checkable Protocol."""

    def test_satisfies_protocol(self) -> None:
        assert isinstance(ProtocolSolver(), Solver)

    def test_does_not_satisfy_without_step(self) -> None:
        assert not isinstance(NoStepSolver(), Solver)


class TestGuidanceCache:
    """`GuidanceCache` LRU semantics."""

    @staticmethod
    def key(observation: str) -> GuidanceKey:
        return GuidanceKey(
            graph_id="g",
            revision=0,
            hops=2,
            query="q",
            last_action="a",
            window=(("a", observation),),
        )

    def test_empty_cache(self) -> None:
        cache = GuidanceCache()
        assert len(cache) == 0
        assert cache.get(self.key("o")) is None
        assert cache.hits == 0
        assert cache.misses == 1

    def test_put_then_get(self) -> None:
        cache = GuidanceCache()
        cache.put(self.key("o"), "guidance")
        assert cache.get(self.key("o")) == "guidance"
        assert cache.hits == 1
        assert cache.misses == 0

    def test_lru_eviction(self) -> None:
        cache = GuidanceCache(max_size=2)
        cache.put(self.key("1"), "v1")
        cache.put(self.key("2"), "v2")
        # Access the first entry to make it most-recently used
        assert cache.get(self.key("1")) == "v1"
        # Add a third entry; the second should be evicted
        cache.put(self.key("3"), "v3")
        assert cache.get(self.key("2")) is None  # evicted
        assert cache.get(self.key("1")) == "v1"
        assert cache.get(self.key("3")) == "v3"
        assert len(cache) == 2

    def test_overwrite_existing_key(self) -> None:
        cache = GuidanceCache()
        cache.put(self.key("o"), "v1")
        cache.put(self.key("o"), "v2")
        assert cache.get(self.key("o")) == "v2"
        assert len(cache) == 1

    def test_clear(self) -> None:
        cache = GuidanceCache()
        cache.put(self.key("o"), "v1")
        cache.put(self.key("p"), "v2")
        cache.clear()
        assert len(cache) == 0
        assert cache.get(self.key("o")) is None

    def test_logs_hits_and_misses(self) -> None:
        cache = GuidanceCache()
        with capture_logs() as logs:
            cache.get(self.key("o"))
            cache.put(self.key("o"), "v")
            cache.get(self.key("o"))
        assert [entry["event"] for entry in logs] == ["guidance_cache_miss", "guidance_cache_hit"]
        assert logs[1]["graph_id"] == "g"
        assert logs[1]["hits"] == 1

    def test_rejects_non_positive_max_size(self) -> None:
        with pytest.raises(ValueError, match="max_size must be positive"):
            GuidanceCache(max_size=0)
        with pytest.raises(ValueError, match="max_size must be positive"):
            GuidanceCache(max_size=-1)


class TestPGAdapterConstruction:
    """`PGAdapter` argument validation."""

    def test_default_arguments(self) -> None:
        graph = SampleGraphs.three_node()
        adapter = PGAdapter(
            solver=StaticSolver(),
            graph=graph,
            llm=ScriptedLLM(),
        )
        assert adapter.graph is graph
        assert isinstance(adapter.cache, GuidanceCache)

    def test_accepts_custom_cache(self) -> None:
        graph = SampleGraphs.three_node()
        cache = GuidanceCache(max_size=2)
        adapter = PGAdapter(
            solver=StaticSolver(),
            graph=graph,
            llm=ScriptedLLM(),
            cache=cache,
        )
        assert adapter.cache is cache

    def test_rejects_negative_guidanace_hops(self) -> None:
        with pytest.raises(ValueError, match="guidance_hops must be non-negative"):
            PGAdapter(
                solver=StaticSolver(),
                graph=SampleGraphs.three_node(),
                llm=ScriptedLLM(),
                guidance_hops=-1,
            )

    def test_rejects_negative_window(self) -> None:
        with pytest.raises(ValueError, match="trajectory_window must be non-negative"):
            PGAdapter(
                solver=StaticSolver(),
                graph=SampleGraphs.three_node(),
                llm=ScriptedLLM(),
                trajectory_window=-1,
            )


class TestPGAdapterStep:
    """End-to-end adapter behavior."""

    async def test_calls_solver_with_agent_state(self) -> None:
        solver = StaticSolver(action="answer")
        graph = SampleGraphs.three_node()
        adapter = PGAdapter(
            solver=solver,
            graph=graph,
            llm=ScriptedLLM(responses=["do this"]),
        )
        action = await adapter.step(
            query="what?",
            trajectory=[],
        )
        assert action == "answer"
        # Solver saw exactly one state.
        assert len(solver.states_seen) == 1
        state = solver.states_seen[0]
        assert isinstance(state, AgentState)
        assert state.query == "what?"
        assert state.trajectory == ()

    async def test_context_contains_guidance(self) -> None:
        solver = StaticSolver()
        adapter = PGAdapter(
            solver=solver,
            graph=SampleGraphs.three_node(),
            llm=ScriptedLLM(responses=["GUIDANCE-BODY"]),
        )
        await adapter.step(query="q", trajectory=[])
        state = solver.states_seen[0]
        assert "GUIDANCE-BODY" in state.context
        assert "### PROCEDURAL GUIDANCE" in state.context

    async def test_empty_trajectory_uses_start_key(self) -> None:
        """Empty trajectory → locate via 'Start' node, generate guidance."""
        graph = SampleGraphs.three_node()
        solver = StaticSolver(action="search")
        llm = ScriptedLLM(responses=["g"])
        adapter = PGAdapter(solver=solver, graph=graph, llm=llm)
        await adapter.step(query="q", trajectory=[])
        assert len(llm.calls) == 1

    async def test_unknown_last_action_uses_full_graph(self) -> None:
        """If the last action isn't in the graph, fall back to the full graph."""
        graph = SampleGraphs.three_node()
        solver = StaticSolver()
        llm = ScriptedLLM(responses=["g"])
        adapter = PGAdapter(solver=solver, graph=graph, llm=llm)
        await adapter.step(
            query="q",
            trajectory=[("completely_unknown_action", "obs")],
        )
        # Still called the LLM (guidance generation proceeds with full graph)
        assert len(llm.calls) == 1

    async def test_cache_hit_on_repeated_call(self) -> None:
        graph = SampleGraphs.three_node()
        solver = StaticSolver()
        llm = ScriptedLLM(responses=["CACHED-GUIDANCE"])
        adapter = PGAdapter(solver=solver, graph=graph, llm=llm)
        # First call → LLM invoked
        await adapter.step(query="q", trajectory=[("start", "")])
        assert len(llm.calls) == 1
        assert adapter.cache.hits == 0
        assert adapter.cache.misses == 1
        # Second call (same trajectory) → cache hit, no new LLM call
        await adapter.step(query="q", trajectory=[("start", "")])
        assert len(llm.calls) == 1
        assert adapter.cache.hits == 1
        assert adapter.cache.misses == 1

    async def test_cache_miss_on_different_observation(self) -> None:
        graph = SampleGraphs.three_node()
        solver = StaticSolver()
        llm = ScriptedLLM(responses=["g1", "g2"])
        adapter = PGAdapter(solver=solver, graph=graph, llm=llm)
        await adapter.step(query="q", trajectory=[("start", "obs1")])
        await adapter.step(query="q", trajectory=[("start", "obs2")])
        # Different observation → different cache key → 2 LLM calls
        assert len(llm.calls) == 2

    async def test_cache_key_includes_graph_id(self) -> None:
        """Two distinct graph instances with the same id share the cache."""
        graph_a = SampleGraphs.three_node()
        graph_b = SampleGraphs.three_node()
        assert graph_a is not graph_b  # different objects
        shared_cache = GuidanceCache()
        solver = StaticSolver()
        llm = ScriptedLLM(responses=["g"])
        adapter_a = PGAdapter(
            solver=solver,
            graph=graph_a,
            llm=llm,
            cache=shared_cache,
        )
        await adapter_a.step(query="q", trajectory=[("start", "")])
        # Second adapter shares the cache → cache hit, no LLM call.
        adapter_b = PGAdapter(
            solver=solver,
            graph=graph_b,
            llm=llm,
            cache=shared_cache,
        )
        await adapter_b.step(query="q", trajectory=[("start", "")])
        assert len(llm.calls) == 1
        assert shared_cache.hits == 1

    async def test_solver_receives_trajectory_as_tuple(self) -> None:
        """The trajectory in AgentState is a tuple, not a list (immutable)."""
        solver = StaticSolver()
        adapter = PGAdapter(
            solver=solver,
            graph=SampleGraphs.three_node(),
            llm=ScriptedLLM(),
        )
        trajectory = [("a", "1"), ("b", "2"), ("c", "3")]
        await adapter.step(query="q", trajectory=trajectory)
        state = solver.states_seen[0]
        assert isinstance(state.trajectory, tuple)
        assert state.trajectory == (("a", "1"), ("b", "2"), ("c", "3"))

    async def test_solver_propagates_exceptions(self) -> None:
        adapter = PGAdapter(
            solver=BoomSolver(),
            graph=SampleGraphs.three_node(),
            llm=ScriptedLLM(),
        )
        with pytest.raises(ValueError, match="kaboom"):
            await adapter.step(query="q", trajectory=[])

    async def test_rejects_non_keyword_agent_state(self) -> None:
        with pytest.raises(TypeError):
            AgentState("q", (), "")  # type: ignore[call-arg]


class TestPGAdapterCacheKey:
    """The guidance cache key covers every input of the guidance prompt."""

    @staticmethod
    def adapter(window: int = 3) -> PGAdapter:
        return PGAdapter(
            solver=StaticSolver(),
            graph=SampleGraphs.three_node(),
            llm=ScriptedLLM(),
            trajectory_window=window,
        )

    def test_empty_trajectory_keys_on_start(self) -> None:
        key = self.adapter().cache_key("q", [])
        assert key == GuidanceKey(
            graph_id="test", revision=0, hops=2, query="q", last_action="Start", window=()
        )

    def test_key_holds_the_trajectory_window(self) -> None:
        trajectory = [("a", "1"), ("b", "2"), ("c", "3")]
        key = self.adapter(window=2).cache_key("q", trajectory)
        assert key.window == (("b", "2"), ("c", "3"))
        assert key.last_action == "c"

    def test_zero_window_keeps_last_action(self) -> None:
        key = self.adapter(window=0).cache_key("q", [("a", "1")])
        assert key.window == ()
        assert key.last_action == "a"

    async def test_shared_cache_misses_on_a_different_revision(self) -> None:
        llm = ScriptedLLM(responses=["g1", "g2"])
        cache = GuidanceCache()
        graph = SampleGraphs.three_node()
        for revision in (0, 1):
            await PGAdapter(
                solver=StaticSolver(),
                graph=graph.model_copy(update={"revision": revision}),
                llm=llm,
                cache=cache,
            ).step(query="q", trajectory=[("start", "")])
        assert len(llm.calls) == 2

    async def test_shared_cache_misses_on_different_guidance_hops(self) -> None:
        llm = ScriptedLLM(responses=["g1", "g2"])
        cache = GuidanceCache()
        for hops in (0, 2):
            await PGAdapter(
                solver=StaticSolver(),
                graph=SampleGraphs.three_node(),
                llm=llm,
                cache=cache,
                guidance_hops=hops,
            ).step(query="q", trajectory=[("start", "")])
        assert len(llm.calls) == 2

    async def test_cache_miss_on_different_query(self) -> None:
        llm = ScriptedLLM(responses=["g1", "g2"])
        adapter = PGAdapter(solver=StaticSolver(), graph=SampleGraphs.three_node(), llm=llm)
        await adapter.step(query="first", trajectory=[("start", "")])
        await adapter.step(query="second", trajectory=[("start", "")])
        assert len(llm.calls) == 2

    async def test_cache_miss_on_different_earlier_step(self) -> None:
        llm = ScriptedLLM(responses=["g1", "g2"])
        adapter = PGAdapter(solver=StaticSolver(), graph=SampleGraphs.three_node(), llm=llm)
        await adapter.step(query="q", trajectory=[("search", "x"), ("start", "")])
        await adapter.step(query="q", trajectory=[("search", "y"), ("start", "")])
        assert len(llm.calls) == 2

    async def test_steps_outside_the_window_share_guidance(self) -> None:
        llm = ScriptedLLM(responses=["g1", "g2"])
        adapter = PGAdapter(
            solver=StaticSolver(),
            graph=SampleGraphs.three_node(),
            llm=llm,
            trajectory_window=1,
        )
        await adapter.step(query="q", trajectory=[("search", "x"), ("start", "")])
        await adapter.step(query="q", trajectory=[("search", "y"), ("start", "")])
        assert len(llm.calls) == 1


class TestPGAdapterLocate:
    """`PGAdapter.locate` matches the last action and extracts its neighbourhood."""

    def test_matched_action_uses_h_hop_neighborhood(self) -> None:
        adapter = PGAdapter(
            solver=StaticSolver(), graph=SampleGraphs.three_node(), llm=ScriptedLLM()
        )
        assert set(adapter.locate("search").nodes) == {"search", "answer"}

    def test_hops_limit_the_neighborhood(self) -> None:
        adapter = PGAdapter(
            solver=StaticSolver(),
            graph=SampleGraphs.three_node(),
            llm=ScriptedLLM(),
            guidance_hops=0,
        )
        assert set(adapter.locate("start").nodes) == {"start"}

    def test_unmatched_action_returns_full_graph(self) -> None:
        graph = SampleGraphs.three_node()
        adapter = PGAdapter(solver=StaticSolver(), graph=graph, llm=ScriptedLLM())
        assert adapter.locate("nope") is graph

    async def test_guidance_prompt_uses_located_subgraph(self) -> None:
        llm = ScriptedLLM(responses=["g"])
        adapter = PGAdapter(
            solver=StaticSolver(), graph=SampleGraphs.three_node(), llm=llm, guidance_hops=0
        )
        await adapter.step(query="q", trajectory=[("answer", "done")])
        user = llm.calls[0]["user"]
        assert "# Subgraph: test\n# Nodes (1):\n  - answer:" in user

# Getting started

Install methodos, describe a procedure as a graph, and wrap the agent you
already have with `PGAdapter`. This guide follows the example in the
project README.

## Requirements

- Python 3.12 or newer.
- An API key for the model you pass to `LiteLLMClient` (the client is backed by
  [litellm](https://github.com/BerriAI/litellm), so any provider litellm
  supports works).

## Install

methodos is not published on PyPI yet. Install it from GitHub:

```bash
pip install "git+https://github.com/sachncs/methodos"
```

Optional extras add capabilities on top of the SQLite-backed core:

```bash
pip install "methodos[postgres] @ git+https://github.com/sachncs/methodos"  # asyncpg, for scaled service deployments
pip install "methodos[vec] @ git+https://github.com/sachncs/methodos"       # sqlite-vec, fuzzy graph match
pip install "methodos[eval] @ git+https://github.com/sachncs/methodos"      # datasets/pandas/tiktoken for the HotpotQA harness
```

## Describe a procedure

A `ProceduralGraph` is a set of action nodes joined by edges. Each edge
carries an `Attribute` with a *condition* (when the transition applies),
*guidance* (how to do it well) and *pitfalls* (what to avoid).

```python
from methodos import Attribute, Edge, Node, ProceduralGraph, Relation

graph = ProceduralGraph(
    id="example",
    nodes={
        "start": Node(id="start"),
        "search": Node(id="search", description="search Wikipedia"),
        "answer": Node(id="answer"),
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
```

## Wrap your solver

Any object with an `async def step(state) -> str` method satisfies the
`Solver` protocol. `PGAdapter` puts the procedural guidance in
`state.context` before it calls your solver.

```python
import asyncio

from methodos import AgentState, LiteLLMClient, PGAdapter


class MySolver:
    async def step(self, state: AgentState) -> str:
        # Use state.context (the procedural guidance) in your LLM prompt.
        return "search"


async def main() -> None:
    adapter = PGAdapter(
        solver=MySolver(),
        graph=graph,
        llm=LiteLLMClient(model="gpt-4o-mini"),
    )
    trajectory: list[tuple[str, str]] = []
    for _ in range(3):
        action = await adapter.step(
            query="What is the capital of France?",
            trajectory=trajectory,
        )
        trajectory.append((action, "(host provides observation)"))


asyncio.run(main())
```

## What happens on each step

1. The agent's last action is matched to a node.
2. The adapter extracts that node's neighbourhood (2 hops by default,
   `guidance_hops=2`).
3. An LLM turns the subgraph into a short guidance paragraph, cached on
   `(graph.id, last_action, last_obs)`.
4. The paragraph is injected into `AgentState.context` and your solver runs.

Improving the graph happens offline, in a separate evolution loop; see
[Architecture](architecture.md) and [Paper mapping](paper-mapping.md).

## Command line

```bash
methodos init      # create a default graph
methodos inspect   # graph summary
methodos serve     # FastAPI on 127.0.0.1:8000
methodos replay    # print recent trajectories
```

## Next steps

- [API reference](api.md) — every public symbol.
- [Evaluation](evaluation.md) — run the paired with/without-graph HotpotQA harness.
- [Deployment](deployment.md) — Docker, environment variables and the production checklist.

# Getting started

This guide installs methodos, describes a procedure as a graph, wraps an agent
with `PGAdapter`, stores the graph, evolves it with `EvolutionEngine`, and
then serves it over REST and the command line.

The Python snippets build on each other, so run them in order in one
session. CI runs every snippet on this page with a scripted stand-in for the
LLM provider (`scripts/doc_reference_check.py`), so they match the current API.
To run them yourself you need a provider API key.

## Requirements

- Python 3.12 or newer.
- An API key for the model you give `LiteLLMClient`. The client uses
  [litellm](https://github.com/BerriAI/litellm), so any provider litellm
  supports works: set `OPENAI_API_KEY` for `gpt-4o-mini`, `ANTHROPIC_API_KEY`
  for `anthropic/...` models, and so on.

## Install

methodos is not on PyPI. Install it from GitHub:

```bash
pip install "git+https://github.com/sachncs/methodos"
```

Extras add optional backends to the SQLite-based core: `postgres` (asyncpg,
for several service replicas), `vec` (sqlite-vec, a storage-only vector index that methodos itself does not
use) and
`eval` (datasets, pandas and tiktoken for the HotpotQA harness, which runs
from a source checkout).

```bash
pip install "methodos[postgres] @ git+https://github.com/sachncs/methodos"
```

## Describe a procedure

A `ProceduralGraph` is a set of action nodes joined by edges. Each edge has an
`Attribute` with a *condition* (when the transition applies), *guidance* (how
to do it well) and *pitfalls* (what to avoid). A `None` condition marks an
unconditional transition.

```python
from methodos import Attribute, Edge, Node, ProceduralGraph, Relation

graph = ProceduralGraph(
    id="qa",
    nodes={
        "search": Node(id="search", description="search Wikipedia for evidence"),
        "answer": Node(id="answer", description="give the final answer"),
    },
    edges=[
        Edge(
            src="search",
            dst="answer",
            relation=Relation.LEADS_TO,
            attribute=Attribute(
                condition="the evidence answers the question",
                guidance="answer in a few words, using the evidence",
                pitfalls="do not repeat the whole observation",
            ),
        ),
    ],
    terminal_ids={"answer"},
)
```

Invalid graphs fail when they are built: an edge to a missing node, a
self-loop, or a terminal that is not a node raises a Pydantic
`ValidationError`.

## Wrap your solver

Any object with an `async def step(self, state) -> str` method satisfies the
`Solver` protocol. On each step `PGAdapter` finds the node that matches the
last action, takes its neighbourhood (2 hops by default), asks the LLM to turn
that subgraph into a short guidance paragraph, and puts the paragraph in
`state.context` before calling your solver.

```python
import asyncio

from methodos import AgentState, LiteLLMClient, PGAdapter


class TwoStepSolver:
    """Searches once, then answers.

    A real solver puts state.context (the procedural guidance) into its own
    LLM prompt and returns the action that model chooses.
    """

    async def step(self, state: AgentState) -> str:
        return "answer" if state.trajectory else "search"


llm = LiteLLMClient(model="gpt-4o-mini")
adapter = PGAdapter(solver=TwoStepSolver(), graph=graph, llm=llm)

query = "Which country is Paris the capital of?"
trajectory: list[tuple[str, str]] = []
action = asyncio.run(adapter.step(query=query, trajectory=trajectory))
trajectory.append((action, "Paris is the capital and largest city of France."))
action = asyncio.run(adapter.step(query=query, trajectory=trajectory))
print(action, adapter.cache.hits, adapter.cache.misses)
```

The host runs the action and records the observation. The guidance cache is
keyed on the graph id, the query, the last action and the recent trajectory
window (`trajectory_window=3` by default).

## Store the graph

`StorageSettings` picks a backend from `PGRAPH_*` variables: `PGRAPH_BACKEND`
(`sqlite` by default, or `filesystem` or `postgres`), `PGRAPH_HOME` (default
`~/.methodos`) and `PGRAPH_POSTGRES_DSN`. `from_env()` reads `os.environ`; you
can also pass a mapping, as here:

```python
from methodos import StorageSettings

repo = StorageSettings.from_env(
    {"PGRAPH_BACKEND": "sqlite", "PGRAPH_HOME": "methodos-data"}
).open()
asyncio.run(repo.save_graph(graph))
stored = asyncio.run(repo.load_graph("qa"))
print(sorted(stored.nodes), stored.revision)
```

Every save increases `revision`. `save_graph_if_revision` writes only if the
stored revision still matches, so concurrent writers cannot overwrite each
other.

## Evolve the graph

`EvolutionEngine` runs the paper's Algorithm 1. Each round it runs the agent
on training tasks, asks a refiner LLM for edits, checks the candidate graph's
structure, and keeps it only if its mean validation score is at least the
current one. An `ActionExecutor` connects the agent's actions to your
environment. Returning `RolloutRunner.TERMINATE_SUCCESS` ends a rollout as a
success.

```python
from methodos import EvolutionEngine, Task
from methodos.evolution import RolloutRunner


class QaEnvironment:
    """Ends the rollout as a success when the agent answers."""

    async def execute(self, action: str) -> str:
        if action == "answer":
            return RolloutRunner.TERMINATE_SUCCESS
        return "Paris is the capital and largest city of France."


engine = EvolutionEngine(
    llm=llm,
    repo=repo,
    train_tasks=[Task(query="Which country is Paris the capital of?", expected="France")],
    val_tasks=[Task(query="Which country is Rome the capital of?", expected="Italy")],
    solver=TwoStepSolver(),
    action_executor=QaEnvironment(),
    k_rounds=2,
)
evolved = asyncio.run(engine.run(stored))
print(sorted(evolved.nodes), evolved.revision)
```

The engine stores every round as an `EvolutionEvent` and saves the final graph
with a revision check. Useful options:

- `gate=PairedBootstrapGate()` (from `methodos.evolution`): accept only a
  statistically supported improvement instead of the paper's `>=` rule.
- `scorer=...`: a `TaskScorer` for fractional scores such as token F1.
- `train_batch_size=S`: use sequential strides of `S` training tasks per
  round, as in the paper.
- `allow_cycles=True`: keep cycles instead of removing cycle-closing edges.

## Serve over REST

The service reads the same `PGRAPH_*` variables plus `METHODOS_*` settings
(see [Deployment](deployment.md)). Start it with uvicorn or the CLI:

```bash
export OPENAI_API_KEY=...          # the service's default model is gpt-4o-mini
# export METHODOS_LLM_MODEL=anthropic/claude-sonnet-4-5 ANTHROPIC_API_KEY=...   # another provider
uvicorn methodos.service.asgi:app --host 127.0.0.1 --port 8000
curl -s http://127.0.0.1:8000/health
```

`methodos.service.asgi:app` configures logging and builds the app from the
environment when uvicorn imports it, and fails at startup if the
configuration is unsafe, for example `METHODOS_ENV=production` without API
keys. Importing `methodos.service` itself has no side effects. To embed the
service or test it, build the app yourself with `ApiApplication`:

```python
from fastapi.testclient import TestClient

from methodos.service import ApiApplication, ServiceSettings

app = ApiApplication(repo=repo, llm=llm, settings=ServiceSettings()).build()
with TestClient(app) as client:
    print(client.get("/v1/graphs/qa").json()["revision"])
    response = client.post(
        "/v1/graphs/qa/guidance",
        json={"query": "Which country is Rome the capital of?", "trajectory": [["search", "..."]]},
    )
    print(response.status_code, response.json()["guidance"])
```

[API reference](api.md) lists every endpoint.

## Command line

The `methodos` command uses the same storage settings:

```bash
methodos init --graph-id qa                 # create an empty graph
methodos init --graph-id qa --from-path graph.json   # or import one from JSON
methodos init --graph-id qa --force         # replace an existing graph
methodos inspect --graph-id qa              # print a summary
methodos replay --graph-id qa --split train # print recorded trajectories
methodos backup ./backups/methodos.db       # online SQLite backup
methodos verify-backup ./backups/methodos.db
methodos serve --host 127.0.0.1 --port 8000 # run the REST service
```

Add `-v` before the command for debug logs, or set `METHODOS_LOG_LEVEL` and
`METHODOS_LOG_FORMAT=json`. `methodos evolve` checks task files and then points
you to the Python API above. `methodos eval --benchmark hotpotqa` runs the
HotpotQA harness from a source checkout with the `eval` extra (see
[Evaluation](evaluation.md)).

## Next steps

- [Architecture](architecture.md): how the packages fit together.
- [API reference](api.md): every public name and endpoint.
- [Paper mapping](paper-mapping.md): equations and Algorithm 1 lines in the code.
- [Deployment](deployment.md): Docker, environment variables and the production checklist.

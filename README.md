# methodos

> *methodos — the way your agent proceeds*

Self-evolving procedural graph adapter for LLM agents.

`methodos` gives any ReAct-style agent **procedural knowledge it can query**
and that improves from execution feedback. A procedural graph is the
procedural counterpart of a knowledge graph: it answers *what to do next* by
showing the agent a small subgraph of admissible next steps. Offline, an LLM
refiner edits the graph based on what worked and what did not, and a gate
keeps an edit only if validation scores do not drop.

methodos is an independent implementation of *Procedural Graphs:
Self-Evolving Execution Structures for LLM Agents* (Lu, Chen, Wu, Arik;
Google; [arXiv 2609.09153](https://arxiv.org/abs/2609.09153), September 2026).
[docs/paper-mapping.md](docs/paper-mapping.md) maps every equation and
Algorithm 1 line to the code. See [Citing](#citing).

## Install

methodos is not on PyPI. Install it from GitHub (Python 3.12 or newer):

```bash
pip install "git+https://github.com/sachncs/methodos"
pip install "methodos[postgres] @ git+https://github.com/sachncs/methodos"   # + asyncpg
pip install "methodos[vec] @ git+https://github.com/sachncs/methodos"        # + sqlite-vec
```

The `eval` (HotpotQA harness) and `dev` extras are for a source checkout:
`uv sync --all-extras`.

## Quick start

Describe a procedure, wrap your agent with `PGAdapter`, and evolve the graph
with `EvolutionEngine`. `LiteLLMClient` reaches any provider
[litellm](https://github.com/BerriAI/litellm) supports, so set the matching
key (`OPENAI_API_KEY` for `gpt-4o-mini`). CI runs these snippets with a
scripted, network-free provider, so they track the current API.

```python
import asyncio

from methodos import (
    AgentState,
    Attribute,
    Edge,
    LiteLLMClient,
    Node,
    PGAdapter,
    ProceduralGraph,
    Relation,
)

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


class TwoStepSolver:
    """Any object with `async def step(self, state) -> str` is a Solver."""

    async def step(self, state: AgentState) -> str:
        # A real solver puts state.context (the guidance) into its LLM prompt.
        return "answer" if state.trajectory else "search"


llm = LiteLLMClient(model="gpt-4o-mini")
adapter = PGAdapter(solver=TwoStepSolver(), graph=graph, llm=llm)
action = asyncio.run(adapter.step(query="Which country is Paris the capital of?", trajectory=[]))
print(action)
```

Evolution needs storage, tasks and a way to run actions in your environment:

```python
from methodos import EvolutionEngine, StorageSettings, Task
from methodos.evolution import RolloutRunner


class QaEnvironment:
    """ActionExecutor: answering ends the rollout as a success."""

    async def execute(self, action: str) -> str:
        if action == "answer":
            return RolloutRunner.TERMINATE_SUCCESS
        return "Paris is the capital and largest city of France."


repo = StorageSettings.from_env().open()  # SQLite under PGRAPH_HOME (~/.methodos)
asyncio.run(repo.save_graph(graph))
engine = EvolutionEngine(
    llm=llm,
    repo=repo,
    train_tasks=[Task(query="Which country is Paris the capital of?", expected="France")],
    val_tasks=[Task(query="Which country is Rome the capital of?", expected="Italy")],
    solver=TwoStepSolver(),
    action_executor=QaEnvironment(),
    k_rounds=2,
)
evolved = asyncio.run(engine.run(asyncio.run(repo.load_graph("qa"))))
print(sorted(evolved.nodes))
```

The [getting-started guide](https://sachncs.github.io/methodos/docs/getting-started/)
walks through each step, plus the REST service and the CLI.

## Service and CLI

```bash
uvicorn methodos.service.asgi:app --host 127.0.0.1 --port 8000   # REST service
methodos init --graph-id qa       # create a graph in the configured store
methodos inspect --graph-id qa    # print a summary
methodos serve                    # the REST service, via the CLI
methodos backup ./methodos-backup.db
```

Storage comes from `PGRAPH_*` variables (`PGRAPH_BACKEND=sqlite|filesystem|postgres`,
`PGRAPH_HOME`, `PGRAPH_POSTGRES_DSN`) and the service from `METHODOS_*`
variables (API keys, roles, tenants, limits, `METHODOS_LOG_LEVEL`,
`METHODOS_LOG_FORMAT`). Staging and production refuse to start without
authentication and durable storage. See [docs/deployment.md](docs/deployment.md).

## How it works

**At each agent step** (paper §3.2), `PGAdapter` matches the last action to a
node (`ActionMatcher`), takes its 2-hop neighbourhood
(`NeighborhoodExtractor`), asks the LLM to turn it into a short guidance
paragraph (`GuidanceGenerator`, cached by `GuidanceCache`), and passes it to
your solver in `AgentState.context`.

**Offline** (paper §3.3, Algorithm 1), `EvolutionEngine` repeats for K rounds:
run the agent on the next stride of training tasks (`RolloutRunner`), ask the
refiner for edits (`Refiner`), build and check the candidate (`StructuralCheck`),
score it on validation tasks, and keep it if the `AcceptanceGate` agrees
(`MeanScoreGate`, the paper's `>=` rule, by default). Rejected candidates go
into a bounded `RejectionMemory` that the refiner sees next round.

## Architecture

| Package | Role |
|---|---|
| `methodos.domain` | Graph model, edits and graph algorithms; no I/O |
| `methodos.guidance`, `methodos.adapter` | Runtime guidance around your `Solver` |
| `methodos.evolution` | Algorithm 1: rollouts, refiner, structural check, gates, rejection memory |
| `methodos.llm` | `LiteLLMClient`, failover, retries, token budgets, circuit breakers |
| `methodos.storage` | SQLite (default), Postgres and filesystem repositories |
| `methodos.jobs` | Durable evolution jobs with leases, retries and idempotency |
| `methodos.service` | FastAPI service (`ApiApplication`) with authentication, tenancy and request hardening |
| `methodos.cli` | The `methodos` command |
| `eval/hotpotqa` | HotpotQA harness with run manifests and paired multi-seed comparison |

Every capability is a `typing.Protocol` with real implementations, every
state change emits a structured log event, and HTTP, storage, LLM and job
work is traced with OpenTelemetry. [docs/architecture.md](docs/architecture.md)
has diagrams of the layering, Algorithm 1 and the request path.

## Evaluation status

One local small-model run is recorded in
[docs/evaluation.md](docs/evaluation.md): `qwen2.5:3b` with live Wikipedia
search and an unevolved example graph, 100 tasks × 3 seeds. In that run the
guidance lowered F1 (0.242 to 0.161). It is a harness check, not a
replication, and no paper-scale run has been done. The paper reports, for
HotpotQA (arXiv 2609.09153, Table 2), 66.30 EM and 78.79 F1 for "Mode 5:
Scratch + Online Evolution" against 58.8 EM and 71.21 F1 for the "Unguided
Baseline (w/o PG)". These
are paper-reported numbers. `eval/hotpotqa/` is the harness for reproducing
them; see [docs/evaluation.md](docs/evaluation.md).

## Documentation

The [web documentation](https://sachncs.github.io/methodos/docs/) renders the
Markdown files in `docs/`:

- [Architecture](docs/architecture.md): packages, interfaces, diagrams
- [API reference](docs/api.md): every public name and REST endpoint, generated from docstrings
- [Paper mapping](docs/paper-mapping.md): equations, Algorithm 1 and divergences
- [Compatibility](docs/compatibility.md): release policy and the 0.1 to 0.2 upgrade
- [Evaluation](docs/evaluation.md): the HotpotQA harness
- [Deployment](docs/deployment.md), [Operations](docs/operations.md),
  [Production readiness](docs/production-readiness.md): running the service
- [Engineering principles](docs/engineering.md) and [Testing](docs/testing.md): house rules and gates

## Development

```bash
uv sync --all-extras
uv run ruff check . && uv run lint-imports
uv run ruff format --check methodos tests scripts eval/hotpotqa/*.py examples
uv run mypy methodos tests scripts eval/hotpotqa/*.py examples
uv run pytest --cov=methodos --cov-fail-under=95
uv run python scripts/doc_reference_check.py check
```

[CONTRIBUTING.md](CONTRIBUTING.md) describes the workflow (small atomic
commits on `master`) and the rules the tests enforce.

## Citing

If you use methodos in research, cite the paper it implements:

```bibtex
@misc{lu2026proceduralgraphs,
  title         = {Procedural Graphs: Self-Evolving Execution Structures for {LLM} Agents},
  author        = {Lu and Chen and Wu and Arik},
  year          = {2026},
  month         = sep,
  eprint        = {2609.09153},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2609.09153},
  note          = {Google}
}
```

## License

Apache-2.0

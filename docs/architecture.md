# Architecture

`methodos` is a self-evolving procedural graph adapter for LLM agents. It wraps
any `Solver` (the host agent's decision function) with procedural guidance that
an LLM writes from a small part of the graph around the agent's last action.
Offline, an LLM refiner edits the graph using execution feedback, and an
acceptance gate keeps an edit only if the graph does not get worse on
validation tasks.

## Paper

methodos implements *Procedural Graphs: Self-Evolving Execution Structures for
LLM Agents* (Lu, Chen, Wu, Arik; Google;
[arXiv 2609.09153](https://arxiv.org/abs/2609.09153), September 2026).
[Paper mapping](paper-mapping.md) maps every equation and Algorithm 1 line to
the code. Cite the paper as:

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

## Packages

| Package | Responsibility | Main types |
|---|---|---|
| `methodos.domain` | Graph model, edits and graph algorithms. No I/O. | `ProceduralGraph`, `Edge`, `Attribute`, `Relation`, the `Edit` union, `GraphEditor`, `GraphAnalyzer`, `ActionMatcher`, `NeighborhoodExtractor`, `TokenTail` |
| `methodos.guidance` | Builds the guidance prompt `Ψ` (paper Eq. 2) and calls the LLM. | `GuidancePrompt`, `GuidanceGenerator` |
| `methodos.adapter` | Runtime inference: locate, extract, generate, then call the solver. | `PGAdapter`, `Solver`, `AgentState`, `GuidanceCache`, `GuidanceKey` |
| `methodos.evolution` | Offline self-evolution, Algorithm 1. | `EvolutionEngine`, `RolloutRunner`, `Refiner`, `StructuralCheck`, `MeanScoreGate`, `PairedBootstrapGate`, `RejectionMemory`, `TrainingStrides` |
| `methodos.llm` | Provider I/O: retries, timeouts, token budgets, circuit breakers and failover. | `LLMClient`, `LiteLLMClient`, `FailoverLLMClient`, `RetryPolicy`, `TokenBudget`, `CircuitBreaker` |
| `methodos.storage` | Persistence of graphs, trajectories, snapshots and evolution events. | `Repository`, `RateLimiter`, `BackupStore`, `FilesystemRepository`, `SQLiteRepository`, `PostgresRepository`, `VectorIndex`, `StorageSettings` |
| `methodos.jobs` | Durable evolution jobs with leases, retries and idempotency keys. | `JobStore`, `SQLiteEvolutionJobStore`, `PostgresEvolutionJobStore`, `EvolutionJobWorker`, `StoreBackedEvolutionRunner` |
| `methodos.service` | The FastAPI service: settings, security, ASGI middleware, routes and errors. | `ApiApplication`, `ServiceSettings`, `RequestHardeningMiddleware`, `ApiKeyAuthenticator`, `HealthRoutes`, `GraphRoutes`, `EvolutionRoutes` |
| `methodos.cli` | The `methodos` command. | `MethodosCli` (`cli = MethodosCli().typer`) |
| `methodos.logs` | structlog and standard-library logging configuration. | `LoggingConfigurator` |
| `methodos.migrations` | Forward-only SQL schema migrations for SQLite and Postgres. | `MigrationRunner`, `Migration` |
| `eval.hotpotqa` | The HotpotQA benchmark harness. It ships in the source tree only, not in the wheel. | `HotpotQAEvaluation`, `PairedComparison` |

`methodos` re-exports the types most callers need (`PGAdapter`, `Solver`,
`AgentState`, `ProceduralGraph`, `EvolutionEngine`, `LiteLLMClient`,
`StorageSettings`, `Task`, ...). Every module declares `__all__`. The generated
[API reference](api.md) lists all of them.

## Package layering

Arrows point from a package to the packages it imports. `domain` imports
nothing else from `methodos`. The service and the CLI sit on top and are the
only places that read environment variables (through `ServiceSettings`,
`TokenBudgetSettings`, `StorageSettings` and `LoggingConfigurator`).

```mermaid
flowchart TD
    cli[methodos.cli] --> storage
    cli --> logs[methodos.logs]
    cli --> domain
    service[methodos.service] --> jobs[methodos.jobs]
    service --> guidance
    service --> llm
    service --> storage
    service --> domain
    evolution[methodos.evolution] --> adapter[methodos.adapter]
    evolution --> llm
    evolution --> storage
    evolution --> domain
    adapter --> guidance[methodos.guidance]
    adapter --> llm
    adapter --> domain
    guidance --> llm
    guidance --> domain
    jobs --> storage
    llm[methodos.llm] --> storage
    storage[methodos.storage] --> migrations[methodos.migrations]
    storage --> domain[methodos.domain]
    eval[eval.hotpotqa] -.-> evolution
    eval -.-> adapter
```

`methodos.llm` imports `methodos.storage` only for the shared SQLite and
Postgres connection plumbing (`storage.backends`) used by the durable token
budgets and circuit breakers.

## Interfaces

Dependencies are swapped through `typing.Protocol` classes, each with real
implementations. `tests/test_public_api.py` pins the exact list.

| Protocol | Implementations in methodos |
|---|---|
| `Solver` | Provided by the host agent (`eval.hotpotqa.solver` has one) |
| `LLMClient` | `LiteLLMClient`, `FailoverLLMClient` |
| `TokenBudget` | `InMemoryTokenBudget`, `SQLiteTokenBudget`, `PostgresTokenBudget`, `ScopedTokenBudget` |
| `CircuitBreaker` | `InMemoryCircuitBreaker`, `SQLiteCircuitBreaker`, `PostgresCircuitBreaker` |
| `Repository` | `FilesystemRepository`, `SQLiteRepository`, `PostgresRepository` |
| `RateLimiter` | `SQLiteRepository`, `PostgresRepository`, `methodos.service.middleware.InMemoryRateLimiter` |
| `BackupStore` | `SQLiteRepository` |
| `VectorIndex` | `SilentVectorIndex`, `SqliteVecIndex` |
| `ActionExecutor` | `NullActionExecutor`, or one from the host |
| `TaskScorer` | `BinaryScorer`, or one from the host (for example token F1) |
| `AcceptanceGate` | `MeanScoreGate` (paper Eq. 5, default), `PairedBootstrapGate` |
| `JobStore` | `SQLiteEvolutionJobStore`, `PostgresEvolutionJobStore` |
| `EvolutionJobExecutor` | Provided by the host |
| `EvolutionRunner`, `IdempotentEvolutionRunner`, `TenantScopedEvolutionRunner` | `StoreBackedEvolutionRunner` |

The capabilities stay separate because the backends really differ: the
filesystem backend has no shared rate limit or backup, and Postgres has no
local backup. The service checks which capabilities a repository provides
instead of assuming them.

## Runtime inference (paper §3.2)

`PGAdapter.step` runs once per agent step:

1. `ActionMatcher.match` maps the last action to a node (`Start` before the
   first step).
2. `NeighborhoodExtractor.extract` takes the `guidance_hops`-hop
   neighbourhood of that node. When nothing matches, the full graph is used.
3. `GuidanceCache` is checked with a `GuidanceKey` made of the graph id and
   revision, `guidance_hops`, the query, the last action and the last
   `trajectory_window` steps.
4. On a miss, `GuidanceGenerator.generate` sends `GuidancePrompt` to the LLM
   at temperature 0 and caches the paragraph.
5. The paragraph goes into `AgentState.context` under
   `### PROCEDURAL GUIDANCE`, and the host `Solver.step` picks the action.

The graph does not change during inference. Evolution produces a new graph,
and a new adapter is built from it.

## Self-evolution (paper §3.3, Algorithm 1)

`EvolutionEngine.run` coordinates the pieces below. Each round is one call to
`EvolutionEngine.run_round`.

```mermaid
flowchart TD
    start([EvolutionEngine.run]) --> eval0["Evaluate G0 on D_val<br/>RolloutRunner.run_all"]
    eval0 --> round{"round k ≤ K?"}
    round -- no --> persist["EvolutionEngine.persist<br/>save_graph_if_revision"]
    persist --> done([return G_K])
    round -- yes --> batch["TrainingStrides.batch(k)<br/>next stride of D_train"]
    batch --> rollout["Diagnostic rollouts<br/>collect_diagnostic_traces"]
    rollout --> refine["Refiner.propose<br/>traces tail L_max + RejectionMemory"]
    refine --> prepare["StructuralCheck.prepare<br/>GraphEditor + GraphAnalyzer"]
    prepare -- diagnostics --> rejectS["RejectionMemory.add<br/>REJECTED_STRUCTURAL"]
    prepare -- candidate --> evalc["Evaluate candidate on D_val"]
    evalc --> gate{"AcceptanceGate.accepts"}
    gate -- yes --> accept["incumbent = candidate<br/>ACCEPTED"]
    gate -- no --> rejectG["RejectionMemory.add<br/>REJECTED_SCORE"]
    accept --> record["Repository.append_evolution_event"]
    rejectS --> record
    rejectG --> record
    record --> round
```

- `RolloutRunner` runs a fresh `PGAdapter` per task. It stops on
  `RolloutRunner.TERMINATE_SUCCESS` or `RolloutRunner.TERMINATE_FAILURE` from
  the `ActionExecutor`, after `max_steps`, or when the solver repeats its last
  action. A `TaskScorer` turns each rollout into a score in `[0, 1]`.
- `Refiner` sends the graph, the last `L_max` tokens of the traces
  (`TraceTail`) and the rejection memory to the LLM. `RefinerResponseParser`
  reads the reply as a JSON array of `kind`-tagged edits.
- `StructuralCheck.prepare` applies the edits in the paper's order
  (`GraphEditor.ordered`: deletions, then additions, then attribute updates),
  removes cycle-closing edges unless `allow_cycles` is set, and checks that
  every node can reach a terminal (`GraphAnalyzer.validate`).
- `MeanScoreGate` accepts when the candidate's mean validation score is at
  least the incumbent's. `PairedBootstrapGate` is an opt-in, stricter gate.
- Every round is stored as an `EvolutionEvent`, and the final graph is saved
  with a compare-and-swap on the starting revision, so a stale run cannot
  overwrite a newer graph.

## Request path (service)

`ApiApplication.build` assembles the FastAPI app. `RequestHardeningMiddleware`
is a pure-ASGI middleware outside the routes. It reads the body once into
`BufferedReceive`, which replays it to the application, so no private
Starlette attributes are touched. When `METHODOS_CORS_ORIGINS` is set,
Starlette's `CORSMiddleware` wraps it: CORS answers browser preflights
before any API-key check or rate limit, and adds its headers to the
middleware's own rejections.

```mermaid
sequenceDiagram
    participant C as Client
    participant M as RequestHardeningMiddleware
    participant A as ApiKeyAuthenticator
    participant R as RateLimiter
    participant H as Route class (GraphRoutes, ...)
    participant S as Repository
    participant L as LLMClient
    C->>M: HTTP request
    M->>M: request_id from x-request-id, bind structlog context
    M->>M: check content-length, BufferedReceive.read (size limit, per-chunk and total timeouts)
    alt public path (/health, /ready, /metrics, /docs, /openapi.json, /redoc)
        M->>H: forward
    else protected path
        M->>R: consume_rate_limit for the client address (when enabled)
        M->>A: authenticate (API key or tenant key), bind tenant_id
        M->>R: consume_rate_limit for the API key (when enabled)
        M->>H: forward with replayed body inside methodos.http.request span
    end
    H->>A: require_role(reader / writer / operator)
    H->>S: load_graph (tenant-prefixed id)
    H->>L: GuidanceGenerator.generate (guidance route only)
    H-->>M: response
    M-->>C: response + security headers, x-request-id, metrics, http_request_completed log
```

A rejection (413, 408, 429, 401, 403) never reaches the routes.
`ErrorResponder` writes it in the same error envelope (`detail`, `code`,
`request_id`) that the routes use. An unexpected exception from a route is
caught by the middleware too and answered with a `500` `internal_error`
envelope, so it carries the same headers, metrics and completion log, and
`request_failed_unexpectedly` is logged with the request context.

The routes are bound methods registered with `add_api_route`:

| Route class | Endpoints |
|---|---|
| `HealthRoutes` | `GET /health`, `GET /ready`, `GET /metrics` |
| `GraphRoutes` | `GET`/`PUT /v1/graphs/{graph_id}`, `POST /v1/graphs`, `POST /v1/graphs/{graph_id}/guidance`, `POST /v1/graphs/{graph_id}/snapshot/{tag}`, `POST /v1/graphs/{graph_id}/rollback/{tag}` |
| `EvolutionRoutes` | `POST /v1/graphs/{graph_id}/evolve`, `GET /v1/evolution/jobs/{job_id}` |

Evolution over HTTP only works when the host injects an `EvolutionRunner`
(for example `StoreBackedEvolutionRunner` on a `JobStore`). Without one, the
endpoint returns 501. A separately supervised `EvolutionJobWorker` claims
queued jobs and runs a host-provided `EvolutionJobExecutor`.

## Data model

```text
ProceduralGraph
  id: str
  schema_version: Literal[1]
  revision: int                  optimistic-concurrency token
  nodes: dict[str, Node]         Node(id, description)
  edges: list[Edge]              Edge(src, dst, relation, attribute), src != dst
  terminal_ids: set[str]
  metadata: dict[str, Any]

Attribute(condition: str | None, guidance: str, pitfalls: str)
Relation: leads_to | requires | replaces
Edit = EditAddNode | EditDeleteNode | EditAddEdge | EditDeleteEdge | EditUpdateAttr
```

The graph models are Pydantic v2 models with `extra="forbid"`, because they
are the persisted and wire format. Everything else uses frozen, slotted
dataclasses.

## Persistence

`StorageSettings.from_env()` picks the backend from `PGRAPH_BACKEND`, and
`StorageSettings.open()` builds it:

| Backend | Class | Use |
|---|---|---|
| `sqlite` (default) | `SQLiteRepository` at `$PGRAPH_HOME/methodos.db` | One host. WAL mode, foreign keys, shared rate limits, online backup. Optional storage-only sqlite-vec index (`PGRAPH_VEC=1`) that host code may fill and query; methodos does not use it. |
| `postgres` | `PostgresRepository` (`PGRAPH_POSTGRES_DSN`) | Several replicas. Pooled asyncpg connections and row locks for compare-and-swap and snapshots. |
| `filesystem` | `FilesystemRepository` under `$PGRAPH_HOME` | Development and CI. JSON files, atomic writes, corrupt records moved to `corrupt/`. Rejected in staging and production. |

SQLite and Postgres share their connection plumbing in `storage.backends`
(`SqliteDatabase`, `PostgresPool`, `OptionalDependency`), and their schemas
move forward through `MigrationRunner`. Job stores, token budgets and circuit
breakers use the same plumbing for their own tables. Every storage operation
runs inside a `methodos.storage.<operation>` OpenTelemetry span
(`StorageTracer`).

## Concurrency

The SDK and the service are async. SQLite work runs in worker threads through
`asyncio.to_thread`, and Postgres uses asyncpg pools. Graph writes take a
revision (`save_graph_if_revision`, `If-Match` over HTTP), so concurrent
writers get a `GraphRevisionConflictError` (HTTP 409) instead of overwriting
each other. Job claims use fenced leases with heartbeat renewal, so a stale
worker cannot finish a job that another worker has taken over.

## Observability

- **Logs:** every module logs through `structlog.get_logger(__name__)` with a
  `snake_case` event name and key-value context. `LoggingConfigurator` sends
  structlog and standard-library records through one processor chain
  (`METHODOS_LOG_LEVEL`, `METHODOS_LOG_FORMAT=console|json`). The middleware
  binds `request_id`, `method`, `path` and `tenant_id`, the routes bind
  `graph_id` or `job_id`, and the worker binds `job_id` while a job runs.
- **Traces:** `methodos.http.request`, `methodos.storage.<operation>`,
  `methodos.llm.attempt`, `methodos.llm.failover`, `methodos.job.execute` and
  `methodos.job.renew_lease`. Without a configured OpenTelemetry SDK they do
  nothing.
- **Metrics:** `/metrics` serves the Prometheus registry. The metric names
  are a contract checked by `tests/test_metrics_contract.py` against
  `docker/prometheus-rules.yml` and `docker/grafana-dashboard.json`.

[Operations](operations.md) lists the events, spans and metrics in full.

## What methodos is not

- Not a planner. The graph holds procedural knowledge, and the solver still
  chooses every action.
- Not a vector store. `PGRAPH_VEC=1` only creates a storage-only sqlite-vec
  index (`SQLiteRepository.vector_index`) for host code. methodos never writes
  to or queries it: `ActionMatcher` matches an action to a node id exactly.
- Not a prompt framework. `Ψ` and the refiner prompt are fixed, with strict
  output formats.
- Not a tool-schema validator. The host agent owns its tools.

## Failure modes

| Failure | What happens |
|---|---|
| Solver raises | The error reaches the caller. Nothing in the graph changes. |
| Transient LLM error | `RetryPolicy` retries with backoff within the total timeout, then raises `LLMError`. Repeated failures open the `CircuitBreaker` (`CircuitOpenError`). |
| Token budget exhausted | `BudgetExceededError` is raised before the request is sent. |
| Refiner reply is not JSON | No edits. The candidate equals the incumbent and is judged like any other. |
| Edit does not fit the graph | `StructuralCheck.prepare` records an `edit_failed` diagnostic and the round is `REJECTED_STRUCTURAL`. |
| Candidate has a node that cannot reach a terminal | Rejected as `REJECTED_STRUCTURAL` with the diagnostics. |
| Concurrent graph write | `GraphRevisionConflictError`, HTTP 409. |
| Corrupt filesystem record | `CorruptRecordError`. The file is moved to `corrupt/`. |

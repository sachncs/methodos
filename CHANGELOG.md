# Changelog

All notable changes to methodos are documented here. Releases use Git tags
with the `vMAJOR.MINOR.PATCH` format and are published by the release workflow.

## 0.2.0

A structural refactor that splits the package into subpackages, replaces
module-level functions with classes, aligns Algorithm 1 with the paper,
and adds structured logging, tracing, documentation checks and a reproducible
evaluation pipeline. Stored graphs stay compatible and the REST routes and
response fields are unchanged, but some service, CLI and schema behaviour
changed (listed below), and the Python API breaks without shims. See
[docs/compatibility.md](docs/compatibility.md#upgrading-from-010-to-020) for the
upgrade table.

### Breaking changes

- **Modules moved, old paths removed.** `methodos.schema` and `methodos.graph`
  are now `methodos.domain` (`schema`, `edits`, `analysis`, `locality`,
  `text`); `methodos.repo` is now the `methodos.storage` package; `llm`,
  `jobs`, `evolution` and `service` are packages with one module per concern.
- **`build_repository()` removed.** Use `StorageSettings.from_env().open()`.
- **`create_app()` removed.** Use `ApiApplication(...).build()` or
  `ApiApplication.from_env(...).build()`. The ASGI entry point is now
  `uvicorn methodos.service.asgi:app`, which configures logging from
  `METHODOS_LOG_LEVEL`/`METHODOS_LOG_FORMAT` and fails closed at import;
  importing `methodos.service` no longer builds an app.
- **`METHODOS_API_KEY` removed.** The service reads keys only from
  `METHODOS_API_KEYS`; setting the old variable stops startup with an error.
- **`methodos init` no longer overwrites.** It exits with code 1 when the
  graph exists; pass `--force` to replace it.
- **CLI errors.** Expected failures (missing graph, bad JSON, corrupt backup,
  bad `PGRAPH_*` setting) print one `error: ...` line on standard error and
  exit with code 1 instead of a traceback.
- **Rate limits per client and per key.** `METHODOS_RATE_LIMIT_PER_MINUTE`
  applies to every protected request per client address before
  authentication, and per API key after it. Clients behind one address share
  a bucket; run uvicorn with `--proxy-headers` behind a proxy.
- **409 wording.** Revision conflicts read `graph '<id>' is not at revision
  <If-Match>` and create conflicts `graph '<id>' already exists`, always with
  the public graph id.
- **`LLMClient` and `CircuitBreaker` need `async close()`.**
  `LiteLLMClient.close` also closes its breaker; `FailoverLLMClient.close`
  closes every provider and raises an `ExceptionGroup` of any failures.
- **Scoped budgets take a `BudgetFactory`** (a callable plus `async
  close()`). `PostgresScopedBudgetFactory` takes `pool=` instead of `dsn=`,
  and `PostgresTokenBudget` takes exactly one of `dsn=` or `pool=`.
- **Dead helpers removed.** The `reserve_scoped_async` method of
  `ScopedTokenBudget` (use `budget_for(scope).reserve_async`) and the
  `is_open` method of `InMemoryCircuitBreaker` (use `allow_request_async`).
- **`HealthRoutes` takes `job_store`** instead of reading the runner's store;
  `ApiApplication` accepts `job_store=` and otherwise uses the store of a
  `StoreBackedEvolutionRunner`.
- **`GuidanceKey` gains `revision` and `hops`.**
- **`SqliteDatabase.connect` is a context manager** that closes the
  connection on exit.
- **Repository protocols merged.** The eight protocols `Repository`,
  `AtomicRepository`, `VersionedRepository`, `SnapshotRepository`,
  `EvolutionAuditRepository`, `LifecycleRepository`, `RateLimitRepository`
  and `BackupRepository` are now `Repository`, `RateLimiter` and
  `BackupStore`.
- **Job store protocols merged.** `EvolutionJobStore`,
  `EvolutionJobLeaseStore` and `EvolutionJobMetricsStore` are now `JobStore`.
  `EvolutionJobStatus` moved from `methodos.service` to `methodos.jobs`.
- **Budget and breaker names swapped.** `TokenBudget` and `CircuitBreaker`
  are now the protocols (replacing `AsyncTokenBudget`,
  `ScopedAsyncTokenBudget` and `AsyncCircuitBreaker`); the in-process classes
  are `InMemoryTokenBudget` and `InMemoryCircuitBreaker`. Budgets route scopes
  with `budget_for(scope)`.
- **Free functions replaced by classes.** Graph functions (`match_node`,
  `neighborhood`, `validate`, `apply_edits`, ...) by `ActionMatcher`,
  `NeighborhoodExtractor`, `GraphAnalyzer`, `GraphEditor` and `Edit.apply`;
  guidance functions by `GuidancePrompt` and `GuidanceGenerator`; evolution
  functions (`run_rollout`, `propose_edits`, `parse_refiner_response`,
  `validate_candidate`, `tail_concat`) by `RolloutRunner`, `Refiner`,
  `RefinerResponseParser`, `StructuralCheck` and `TraceTail`; retry and
  validation helpers by `RetryPolicy`, `StorageComponent`, `RequestValidator`
  and `ApiKeyRoles`; `tail_tokens` by `TokenTail`.
- **No underscore names.** Attributes such as `self._pool` are public or
  gone; code that reached into them breaks.
- **Log events renamed.** Every log line is a `snake_case` event with
  key-value context (for example `sqlite_backup_created`), so log-based
  alerts on the old sentences must change.
- **`aiosqlite` dropped.** SQLite runs through `sqlite3` in worker threads.
- **`EditDeleteEdge.relation` removed.** The field was required in 0.1.0. The
  edit models still forbid unknown fields, so a `delete_edge` edit that
  carries `relation` is now rejected; drop the field.

### Algorithm 1, closer to the paper

- Training batches are drawn in sequential strides with
  `EvolutionEngine(train_batch_size=...)`.
- Cycles are repaired by removing cycle-closing edges instead of rejecting
  the candidate.
- `EditDeleteEdge` deletes every edge between its endpoints, and deletions are
  applied before additions.
- `Attribute.condition` may be `null` for unconditional transitions. Together
  with the removal of `EditDeleteEdge.relation` (see Breaking changes), this
  is one of two schema changes.
- Fractional task scores in `[0, 1]` through a `TaskScorer`.
- The rejection memory stores full edits with the validation score or the
  structural diagnostics.
- The guidance cache key includes the graph revision, the guidance radius,
  the query and the trajectory window.
- One `L_max` default (`Refiner.DEFAULT_L_MAX_TOKENS`, 8000 tokens).
- New opt-in `PairedBootstrapGate`; `scripts/gate_simulation.py` measures
  gate false-acceptance rates on no-op candidates.

### Added

- `EvolutionEngine`, `Repository`, `StorageSettings`, `Task` and `Trajectory`
  exported from `methodos`.
- `ApiApplication`, `ServiceSettings`, `TokenBudgetSettings`,
  `RequestHardeningMiddleware` with `BufferedReceive` (replacing the private
  `request._receive` hack), route classes and `ErrorResponder`.
- `MethodosCli` with bound Typer commands (`cli = MethodosCli().typer`).
- `METHODOS_LLM_MODEL` selects the service's LLM model (default
  `gpt-4o-mini`).
- `methodos init --force`.
- `LoggingConfigurator` (`METHODOS_LOG_LEVEL`, `METHODOS_LOG_FORMAT`),
  structured events across domain, evolution, storage, jobs, LLM and service,
  with `request_id`, `tenant_id`, `graph_id` and `job_id` context.
- OpenTelemetry spans for storage operations and the job lifecycle, next to
  the existing HTTP and LLM spans.
- Shared SQLite and Postgres plumbing (`SqliteDatabase`, `PostgresPool`,
  `OptionalDependency`) for repositories, job stores, budgets and breakers.
- HotpotQA run manifests, per-task results, summaries and a multi-seed paired
  comparison with bootstrap confidence intervals.
- `SqliteRestoreDrill --seed`, used by the CI and weekly recovery drills.
- Documentation rewritten for the new packages, with the paper citation,
  diagrams, a generated API reference (`scripts/doc_reference_check.py
  generate`) and a CI check that every doc reference resolves and every doc
  sample runs.

### Fixed

Service and CLI:

- CORS is the outermost middleware: preflights are answered before
  authentication and rate limiting, and 401, 413 and 429 responses carry CORS
  headers.
- Request bodies have a total read deadline
  (`METHODOS_BODY_READ_TOTAL_TIMEOUT_SECONDS`, default 30), so a client cannot
  trickle bytes to hold a connection; it gets 408.
- Unhandled route errors return the `internal_error` envelope with
  `x-request-id`, security headers, metrics and a log line carrying
  `tenant_id`.
- The HTTP method metric label is bounded: unknown methods are `other`.
- `METHODOS_TENANT_KEYS` rejects a key shared by two tenants.
- `METHODOS_RATE_LIMIT_PER_MINUTE` and `METHODOS_MAX_BODY_BYTES` errors name
  the variable; blank values use the default.
- Importing `methodos.service` has no side effects.

LLM:

- Circuit breakers share one half-open state machine (`BreakerPolicy`,
  `BreakerState`, `BreakerDecision`); the in-memory breaker now admits exactly
  one probe.
- Token budgets are checked after the circuit and charged per dispatched
  attempt: retries are charged, shed requests are not.
- A provider hang cut off by the total timeout counts as a breaker failure.
- Scoped Postgres budgets share one connection pool instead of one per scope.

Storage and jobs:

- SQLite connections opened by `SqliteDatabase.connect` are closed.
- `PostgresPool.open` is serialised and publishes the pool only after schema
  setup; a failed setup closes the pool.
- Schema setup and migrations are atomic: SQLite under `BEGIN IMMEDIATE`,
  Postgres in one transaction under `pg_advisory_xact_lock`.
- `FilesystemRepository.save_graph` and `restore_snapshot` hold the graph
  lock, so concurrent saves and restores cannot lose a revision.
- Lease renewal retries transient storage errors until the lease is about to
  expire.
- Worker shutdown requeues the in-flight job (or fails it at `max_attempts`)
  instead of marking it `cancelled`, and a job claimed during cancellation is
  released.
- Creating a rate-limit bucket for a new key deletes every bucket whose
  window has ended, so `rate_limits` / `methodos_rate_limits` stay bounded.
- `PGRAPH_VEC_DIM` must be a positive integer; a malformed or non-positive
  value raises an error that names the variable, and a blank value uses the
  default of 1536.

Algorithm and domain:

- An evolution run that raises in a later round saves earlier accepted
  progress before re-raising and logs `evolution_aborted`.
- Cycle detection and repair are iterative, so long graphs cannot overflow
  the stack.
- Extracted subgraphs keep the parent graph id (the `<id>::sub::...` and
  `<id>::full_fallback` ids are gone), so long ids stay within the 128-char
  limit, and their nodes follow graph insertion order.
- `EditAddEdge` rejects a duplicate `(src, dst, relation)` triplet whatever
  its attribute.
- The refiner parser accepts JSON in a markdown fence or surrounded by prose.

Evaluation and deployment:

- The HotpotQA harness runs every non-answer step through the search
  backend, records the observation and shows earlier steps to the solver.
  The answer (and a search query) is the first non-empty line after the
  last `Answer:` (or `Search:`) marker.
- `docker/compose.yml` forwards every documented `METHODOS_*` variable.
- The docs describe `PGRAPH_VEC` as a storage-only index (methodos does not
  use it for node matching) and quote the paper's Table 2 labels exactly.

### Quality gates

- Convention test with zero allowed violations (no underscore names, free
  functions, nested functions, lambdas or private access).
- Golden snapshots for the REST contract, CLI output, persisted records and
  backups; public API and protocol list snapshot; metrics contract test;
  required log events test.
- `MethodosTestCase` isolates logging state between tests; every test is a
  class.
- Postgres backends count toward the 95% coverage gate.
- Hypothesis state machines and property tests, import-linter layer
  contracts, xenon complexity thresholds and mutmut mutation testing.
- The product site renders `docs/*.md` directly, with search, dark mode,
  accessibility tests and a Lighthouse budget.

### Earlier unreleased changes

- Migrated the product site to Astro and GitHub Pages artifact deployment.
- Added responsive product UI, procedural graph visual, and new methodos mark.
- Added stable API error envelopes, request correlation, and `If-Match`
  optimistic-concurrency updates.
- Added LLM circuit breaking, browser smoke tests, container SBOM generation,
  and vulnerability scanning.

## Compatibility policy

- While the version is 0.x, a minor release may break the Python API; every
  break is listed here and in `docs/compatibility.md`, without shims.
- HTTP response fields and persisted data stay compatible within a release
  line; persisted-schema changes require a migration and a migration note.
- Graph `schema_version` changes require a migration runner before the version
  is accepted by a production repository.

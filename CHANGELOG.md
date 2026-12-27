# Changelog

All notable changes to methodos are documented here. Releases use Git tags
with the `vMAJOR.MINOR.PATCH` format and are published by the release workflow.

## 0.2.0

A structural refactor that splits the package into subpackages, replaces
module-level functions with classes, aligns Algorithm 1 with the paper,
and adds structured logging, tracing, documentation checks and a reproducible
evaluation pipeline. The REST API, CLI commands and stored data stay
compatible; the Python API breaks without shims. See
[docs/compatibility.md](docs/compatibility.md#upgrading-from-010-to-020) for the
upgrade table.

### Breaking changes

- **Modules moved, old paths removed.** `methodos.schema` and `methodos.graph`
  are now `methodos.domain` (`schema`, `edits`, `analysis`, `locality`,
  `text`); `methodos.repo` is now the `methodos.storage` package; `llm`,
  `jobs`, `evolution` and `service` are packages with one module per concern.
- **`build_repository()` removed.** Use `StorageSettings.from_env().open()`.
- **`create_app()` removed.** Use `ApiApplication(...).build()` or
  `ApiApplication.from_env(...).build()`. `uvicorn methodos.service:app`
  still works and still fails closed at import time.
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
- The guidance cache key includes the query and the trajectory window.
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

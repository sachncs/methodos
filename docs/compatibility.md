# Compatibility and release policy

methodos follows semantic versioning for the Python package and uses explicit
`schema_version` values for persisted graphs. A release may add fields with
safe defaults, but it must not silently reinterpret existing graph data.

While the version is 0.x, a minor release may break the Python API. Breaks are
made outright, with no compatibility shims, aliases or deprecated re-exports,
and every one is listed in `CHANGELOG.md` and on this page. From 1.0, breaking
changes require:

1. a major version increment;
2. an entry in `CHANGELOG.md`;
3. migration code and migration tests for persisted data; and
4. updated API documentation and examples.

What is pinned by tests, so a change to it is always deliberate:

- the exported names of every public module and the list of protocols
  (`tests/test_public_api.py`);
- the REST contract, CLI output and persisted record formats (golden snapshots
  in `tests/golden/`);
- the Prometheus metric names used by alerts and dashboards
  (`tests/test_metrics_contract.py`).

## Upgrading from 0.1.0 to 0.2.0

0.2.0 reorganises the package into subpackages and replaces module-level
functions with classes. Stored graphs need no data migration. Python code
that imported anything other than the top-level `methodos` names needs the
changes below.

### Schema changes

- **Breaking:** `EditDeleteEdge` no longer has a `relation` field. In 0.1.0
  it was required; in 0.2.0 the model still forbids unknown fields, so a
  `delete_edge` edit that carries `relation` (for example
  `{"kind": "delete_edge", "src": "a", "dst": "b", "relation": "leads_to"}`)
  now fails validation. Drop the field: the edit removes every edge from
  `src` to `dst`, whatever its relation.
- `Attribute.condition` now accepts `null` for an unconditional transition.
  Graphs written by 0.1.0 still load unchanged.

### Modules moved

<!-- doc-test: historical (names in the 0.1.0 column no longer exist) -->

| 0.1.0 | 0.2.0 |
|---|---|
| `methodos.schema` | `methodos.domain.schema` (graph models) and `methodos.domain.edits` (`Edit` and the edit models) |
| `methodos.graph` | `methodos.domain.analysis`, `methodos.domain.locality`, `methodos.domain.edits` |
| `methodos.repo` | `methodos.storage` (`contracts`, `filesystem`, `sqlite`, `postgres`, `vector`, `settings`, `backends`) |
| `methodos.llm` (module) | `methodos.llm` package (`client`, `retry`, `budget`, `breaker`, `errors`) |
| `methodos.jobs` (module) | `methodos.jobs` package (`models`, `store`, `worker`, `runner`) |
| `methodos.evolution` (module) | `methodos.evolution` package (`engine`, `rollout`, `refiner`, `gate`, `memory`) |
| `methodos.service` (module) | `methodos.service` package (`app`, `settings`, `security`, `middleware`, `routes`, `models`, `errors`, `budgets`, `runners`, `metrics`) |

The top-level `methodos` package still exports `PGAdapter`, `Solver`,
`AgentState`, `GuidanceCache`, the graph and edit models, `LLMClient` and
`LiteLLMClient`, and now also `EvolutionEngine`, `Repository`,
`StorageSettings`, `Task` and `Trajectory`.

### Functions replaced by classes

<!-- doc-test: historical (names in the 0.1.0 column no longer exist) -->

| Removed in 0.2.0 | Use instead |
|---|---|
| `methodos.repo.build_repository()` | `StorageSettings.from_env().open()` |
| `methodos.service.create_app(...)` | `ApiApplication(...).build()` or `ApiApplication.from_env(...).build()` |
| `uvicorn methodos.service:app` | `uvicorn methodos.service.asgi:app` (importing `methodos.service` no longer builds an app) |
| `graph.match_node` | `ActionMatcher.match` |
| `graph.neighborhood` | `NeighborhoodExtractor.extract` |
| `graph.validate`, `has_cycle`, `has_reachable_terminal`, `has_path_to`, `adjacency`, `infer_terminals` | `GraphAnalyzer` methods |
| `graph.apply_edits`, `graph.apply_single` | `GraphEditor.apply` and each edit's `apply` method |
| `guidance.generate_guidance`, `format_graph_for_prompt`, `format_trajectory_window` | `GuidanceGenerator.generate`, `GuidancePrompt` |
| `evolution.run_rollout`, `execute_action` | `RolloutRunner.run`, `RolloutRunner.run_all` |
| `evolution.score`, `mean_score` | `RolloutBatch.scores`, `RolloutBatch.mean_score` |
| `evolution.tail_concat`, `repo.tail_tokens` | `TraceTail.render`, `TokenTail.truncate` |
| `evolution.propose_edits` | `Refiner.propose` |
| `evolution.parse_refiner_response`, `item_to_edit` | `RefinerResponseParser.parse` |
| `evolution.validate_candidate` | `StructuralCheck.prepare` |
| `llm.is_retryable_provider_error` | `RetryPolicy.is_retryable` |
| `repo.validate_storage_component` | `StorageComponent.validate` |
| `service.validate_graph_id`, `validate_tenant_id`, `validate_idempotency_key`, `validate_cors_origins`, `validate_runtime_mode` | `RequestValidator` static methods |
| `service.parse_api_key_roles`, `validate_api_key_roles` | `ApiKeyRoles.parse`, `ApiKeyRoles.validate_keys` |

### Protocols merged or renamed

<!-- doc-test: historical (names in the 0.1.0 column no longer exist) -->

| 0.1.0 | 0.2.0 |
|---|---|
| The eight repository protocols `Repository`, `AtomicRepository`, `VersionedRepository`, `SnapshotRepository`, `EvolutionAuditRepository`, `LifecycleRepository`, `RateLimitRepository`, `BackupRepository` | `Repository` (graphs, revisions, snapshots, trajectories, evolution events, lifecycle), `RateLimiter`, `BackupStore` |
| `EvolutionJobStore`, `EvolutionJobLeaseStore`, `EvolutionJobMetricsStore` | `JobStore` |
| `AsyncTokenBudget`, `ScopedAsyncTokenBudget` (protocols) and the `TokenBudget` class | `TokenBudget` (protocol, with `budget_for(scope)`), `InMemoryTokenBudget` (the old in-process class) |
| `AsyncCircuitBreaker` (protocol) and the `CircuitBreaker` class | `CircuitBreaker` (protocol), `InMemoryCircuitBreaker` (the old in-process class) |
| `methodos.service.EvolutionJobStatus` | `methodos.jobs.EvolutionJobStatus` |

### Protocol and constructor changes

- `LLMClient` and `CircuitBreaker` now declare `async close()`. Custom LLM
  clients and breakers must implement it (a no-op is fine).
  `LiteLLMClient.close` also closes its breaker, and `FailoverLLMClient.close`
  closes every provider.
- `ScopedTokenBudget` takes a `BudgetFactory`: a callable that builds the
  budget of a scope, plus `async close()`, which `ScopedTokenBudget.close`
  calls once after closing the scoped budgets.
- `PostgresScopedBudgetFactory` takes `pool=` (a `PostgresPool`, for example
  from `PostgresTokenBudget.shared_pool`) instead of `dsn=`, and every scope
  borrows that one pool. `PostgresTokenBudget` takes exactly one of `dsn=`
  (it owns the pool) or `pool=` (it borrows the pool and leaves it open).
- The `reserve_scoped_async` method of `ScopedTokenBudget` and the `is_open`
  method of `InMemoryCircuitBreaker` are gone. Use
  `budget_for(scope).reserve_async(...)` and `allow_request_async()`.

### Behaviour changes

These follow the paper more closely (see [Paper mapping](paper-mapping.md)):

- Cycles in a candidate graph are repaired by removing cycle-closing edges
  instead of rejecting the candidate (`GraphAnalyzer.repair_cycles`).
- An `EditDeleteEdge` removes every edge between its endpoints, and a batch
  applies deletions before additions (`GraphEditor.ordered`).
- `Attribute.condition` may be `None` for an unconditional transition.
- Task scores may be fractional in `[0, 1]` through a `TaskScorer`; scores
  outside that range raise `ValueError`.
- `EvolutionEngine(train_batch_size=S)` draws training batches in sequential
  strides; the default still uses the whole training split every round.
- The rejection memory stores the full edits plus the validation score or the
  structural diagnostics, and the refiner sees them.
- The guidance cache key includes the graph id and revision, `guidance_hops`,
  the query and the trajectory window (`GuidanceKey`), so different queries
  never share guidance, and a saved graph change or a different radius never
  reuses stale guidance.
- One `L_max` default, `Refiner.DEFAULT_L_MAX_TOKENS` (8000 tokens).
- New opt-in `PairedBootstrapGate`; the default gate is still the paper's
  `>=` rule (`MeanScoreGate`).
- Log event names changed to `snake_case` events with key-value context (for
  example `sqlite_backup_created` instead of a sentence). Log-based alerts
  must use the names in [Operations](operations.md#structured-log-events).
- `aiosqlite` is no longer a dependency; SQLite runs through `sqlite3` in
  worker threads.

These change the service, the CLI and the runtime:

- The service reads API keys only from `METHODOS_API_KEYS`. Setting the old
  single-key `METHODOS_API_KEY` stops startup with an error instead of being
  used, so an old configuration cannot silently run without authentication.
- `uvicorn methodos.service.asgi:app` is the ASGI entry point. It configures
  logging from `METHODOS_LOG_LEVEL` and `METHODOS_LOG_FORMAT`; importing
  `methodos.service` no longer builds an app.
- `METHODOS_RATE_LIMIT_PER_MINUTE` now applies per client address before
  authentication, and per API key after it. Clients behind one address share
  the address bucket.
- Revision conflicts (HTTP 409) read `graph '<id>' is not at revision <N>`,
  and create conflicts read `graph '<id>' already exists`, always with the
  public graph id.
- Unhandled route errors return the `internal_error` envelope with the
  request id and security headers. CORS headers are also set on 401, 413 and
  429 responses, and preflight requests are answered before authentication.
- Request bodies have a total read deadline,
  `METHODOS_BODY_READ_TOTAL_TIMEOUT_SECONDS` (30 seconds by default).
- `METHODOS_LLM_MODEL` selects the service's LLM model (default
  `gpt-4o-mini`).
- `METHODOS_TENANT_KEYS` rejects one API key assigned to two tenants.
- HTTP methods outside the standard set are labelled `other` in the request
  metrics.
- `methodos init` refuses to replace an existing graph unless `--force` is
  passed. Expected CLI failures print one `error: ...` line on standard error
  and exit with code 1.
- Token budgets are charged once per dispatched LLM attempt, after the
  circuit check: retries are charged, requests shed by an open circuit are
  not. A provider hang cut off by the client's total timeout counts as a
  circuit-breaker failure.
- A half-open in-memory circuit breaker admits exactly one probe, like the
  SQLite and Postgres breakers.
- Worker shutdown requeues the in-flight evolution job (or marks it failed
  once `max_attempts` is reached) instead of setting `cancelled`.
- An evolution run that raises in a later round saves the progress accepted
  in earlier rounds before re-raising, and logs `evolution_aborted`.
- Extracted subgraphs keep the parent graph id, so the guidance prompt header
  shows the parent id.
- `EditAddEdge` rejects an edge whose `(src, dst, relation)` triplet already
  exists, whatever its attribute.

## Releases

The CI release workflow validates tagged releases before publishing generated
release notes, Python distribution artifacts, and a `release-manifest.json`
asset that binds the package version and source revision to the immutable signed
container digest.

Operators can validate that binding before deployment with:

```bash
uv run python scripts/verify_release_manifest.py release-manifest.json \
  --package-version 0.2.0 \
  --source-revision <verified-commit-sha> \
  --image ghcr.io/sachncs/methodos@sha256:<verified-digest>
```

The verifier rejects mutable image tags, malformed commit identifiers, unexpected
manifest fields, and mismatched release identity values.

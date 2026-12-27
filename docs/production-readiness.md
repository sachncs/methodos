# Production-readiness audit

This document records the repository-wide review performed against the local
checkout. Items marked **done** are implemented in the current tree; items
marked **open** are the remaining work required before calling the system
production-ready.

## Done in the 0.2.0 refactor

- The package is split into `domain`, `guidance`, `adapter`, `evolution`,
  `llm`, `storage`, `jobs`, `service` and `cli` with import-linter layer
  contracts (`uv run lint-imports`); see [Architecture](architecture.md).
- Module-level functions, nested functions, lambdas and underscore names are
  gone. `tests/conventions/test_code_conventions.py` requires zero violations
  repo-wide.
- The public API and the exact list of 17 protocols are pinned by
  `tests/test_public_api.py`; breaking changes are listed in
  [Compatibility](compatibility.md) without shims.
- Golden snapshots pin the REST contract (tenancy, idempotency, rate-limit
  headers), CLI output, persisted records and the backup round trip.
- Every state change emits a structured `snake_case` event; the service binds
  `request_id`, `tenant_id`, `graph_id` and `job_id` context, and
  `tests/test_log_events.py` asserts the events operators rely on.
- OpenTelemetry spans cover HTTP requests, storage operations, LLM attempts
  and failover, job execution and lease renewal.
- The request body is replayed by a pure-ASGI `RequestHardeningMiddleware`
  with `BufferedReceive` instead of private Starlette attributes.
- Algorithm 1 follows the paper more closely (sequential training strides,
  cycle repair, full rejection memory, fractional scores, one `L_max`), with
  an opt-in `PairedBootstrapGate` measured by `scripts/gate_simulation.py`.
- The HotpotQA harness writes run manifests and per-task results and compares
  seeds with paired bootstrap intervals. One local run (qwen2.5:3b, live
  Wikipedia, unevolved example graph) is recorded; no paper-scale run yet
  (see [Evaluation](evaluation.md)).
- Documentation is generated or checked against the code: `docs/api.md` is
  generated from docstrings with griffe.

## Done before 0.2.0

- Static product site migrated from React/Vite/Tailwind to Astro.
- GitHub Pages uses the official artifact/deploy workflow; no Jekyll files or
  Jekyll deployment flags remain.
- Product page, responsive layout, graph visual, and logo were redesigned.
- Python tests, Ruff, mypy, Astro checks, npm audit, browser smoke tests, and
  Docker builds run in local verification and CI.
- Evaluation harnesses and public examples are included in the Ruff, formatting,
  and mypy gates; their Protocol implementations are checked against the same
  public interfaces as the core package.
- API trajectory pairs, graph IDs, storage components, and request payloads
  have explicit validation.
- Duplicate graph creation uses an atomic repository capability where
  available and returns HTTP 409.
- SQLite rejects unsupported schema versions instead of silently operating on
  an unknown database.
- LLM requests have a total timeout covering provider attempts and retry
  backoff, bounded output, retry limits, and exponential backoff.
- Optional `sqlite-vec` no longer prevents the base production image from
  starting.
- `/health`, `/ready`, and `/metrics` are available; bounded request IDs,
  security headers, `Cache-Control: no-store`, request counters, and latency
  histograms are emitted.
- Authentication and authorization failures emit a low-cardinality counter
  split only by `unauthorized` and `forbidden`; credentials, tenant IDs, and
  request identifiers are never metric labels.
- Optional API-key authentication and explicit CORS origins are supported.
- Optional bounded per-process request limiting returns 429 with `Retry-After`.
- Engineering boundaries, house rules and structural polymorphism are
  documented in [Engineering principles](engineering.md).
- API errors use a stable envelope with error codes and request IDs.
- Graph updates use optimistic concurrency via revision tokens and `If-Match`.
- Evolution finalization uses repository compare-and-swap when the configured
  backend supports it, preventing a stale worker from overwriting a newer
  graph revision.
- CI generates an SBOM, scans the container, retains the SBOM artifact, and
  runs desktop/mobile browser smoke tests.
- A low-cardinality Grafana service dashboard is versioned with the Prometheus
  rules; deployment-specific datasource wiring, ownership, paging, and
  retention remain operational responsibilities.
- Tagged releases publish the runtime image to GHCR with BuildKit SBOM and
  provenance attestations, then sign the immutable digest with keyless Cosign.
- Tagged releases also publish `release-manifest.json`, binding the package
  version and source revision to the signed immutable image digest for
  independent operator verification.
- `scripts/verify_release_manifest.py` strictly validates release manifests and
  release identity expectations; the tagged release workflow runs this verifier
  before publishing artifacts.
- Dependabot tracks Python, site, and GitHub Actions dependencies weekly, and
  tagged releases verify the Git tag matches the Python package version.
- Tagged releases are validated and published by `.github/workflows/release.yml`;
  Python quality gates and the Astro build/audit now complete before registry
  publication, reducing partial-release risk.
- Contributor, security-reporting, code-ownership, and pull-request checklist
  artifacts are versioned in `CONTRIBUTING.md`, `SECURITY.md`,
  `.github/CODEOWNERS`, and `.github/pull_request_template.md`; protected-branch
  enforcement remains a repository-settings responsibility.
- An optional pooled Postgres repository supports horizontal service replicas;
  its startup schema is idempotent and lifecycle-managed by FastAPI.
- Postgres CRUD, compare-and-swap, snapshots, trajectories, and cursor
  iteration run against a disposable database in CI and can be run locally.
- Postgres- and SQLite-backed request windows are shared atomically across
  service processes; filesystem retains the documented process-local limiter.
- Static API authentication supports overlapping keys for zero-downtime
  rotation; external identity and role management remain deployment work.
- API-key role mappings fail startup when they reference an unconfigured key,
  preventing silent least-privilege configuration drift.
- Snapshot rollback now requires the explicit `operator` role; ordinary writer
  keys cannot perform this destructive graph operation.
- Operator snapshot creation is revision-guarded across filesystem, SQLite, and
  Postgres backends; the Postgres implementation locks the graph row for the
  duration of the snapshot transaction. Release approval, identity, and
  promotion policy remain deployment responsibilities.
- The core CLI no longer imports optional benchmark dependencies until the
  `eval` command is invoked.
- The development/test environment installs Starlette's recommended `httpx2`
  transport for `TestClient`, removing the deprecated `httpx` fallback; one
  AnyIO warning remains in Starlette's internals and is tracked for upstream
  compatibility updates.
- SQLite has an online, atomic, integrity-checked backup capability exposed
  through `methodos backup`, plus `methodos verify-backup` for recovery
  validation; scheduling, retention, and restore drills remain operational
  responsibilities.
- CI cancels stale runs for the same branch or pull request so deployment
  evidence comes from the newest revision.
- Evolution rollouts accept a polymorphic `ActionExecutor` strategy, so hosts
  can wire tools without monkeypatching module globals.
- Filesystem, SQLite, and Postgres repositories can persist immutable
  evolution round events, including outcome and score deltas; approval and
  promotion policy remains an explicit service concern.
- LLM attempts emit model/attempt OpenTelemetry spans and cancellation now has
  an explicit rollout regression test; collector/exporter policy remains a
  deployment concern.
- SQLite and Postgres repository bootstrap now use a contiguous, forward-only
  migration runner; future schema versions still require a reviewed migration
  and corresponding data-model compatibility tests.
- The local release gate exercises parallel HTTP reads and compare-and-swap
  writers through FastAPI, alongside concurrent evolution-job claims and a
  worker storage-outage recovery test.
- The HTTP load probe supports hard-capped repeated-round and duration-based
  soak modes; CI runs five 1,000-request rounds, while local operators can run
  a bounded duration soak (up to 3,600 seconds and 100,000 requests) and
  review aggregate throughput plus p95/p99 latency.
- The Astro browser suite runs axe-core accessibility-budget checks for both
  desktop and mobile projects; the public product palette now satisfies the
  audited WCAG contrast checks.
- Playwright also stores deterministic desktop/mobile product screenshots with
  a small cross-platform raster tolerance, so layout drift is reviewed in CI.
- `SQLiteEvolutionJobStore` now persists queued-job state across process
  restarts and atomically deduplicates idempotency keys; the optional
  `PostgresEvolutionJobStore` provides the same contract for horizontal
  deployments. `EvolutionJobWorker` now atomically claims jobs and records
  success, failure, and cancellation around an injected executor; persisted
  fenced lease tokens, heartbeat renewal, bounded retries, and expired-lease
  recovery prevent abandoned jobs from remaining stuck indefinitely or being
  finalized by a stale worker. Queue counts are exposed through
  Prometheus metrics, and the worker has a cancellable supervised loop with
  heartbeat/error state that survives transient storage failures.
- The evolution API verifies graph ownership before queueing work and maps
  idempotency-key reuse conflicts to a stable HTTP 409 response. Durable
  SQLite/Postgres runners now bind jobs and idempotency keys to tenants and
  hide status from other tenants; configurable active-job quotas reject work
  atomically with HTTP 429 before a tenant or graph can overload the queue. External
  runners must implement the same capability before tenant mode accepts them.
- Worker liveness heartbeats now continue during long-running execution for
  both leased and host-owned non-leased executors, and cancellation cleans up
  execution and heartbeat tasks together.
- Worker cancellation (shutdown or redeploy) requeues the in-flight job, or
  marks it failed once `max_attempts` is reached, instead of setting a
  terminal `cancelled` status. A job claimed while the worker is being
  cancelled is released the same way. If that update fails, the original
  cancellation still propagates and the job comes back when its lease
  expires. Lease renewal retries transient storage errors until the lease is
  about to expire.
- Schema setup is atomic and safe for processes starting at the same time:
  SQLite applies the schema and migrations in one `BEGIN IMMEDIATE`
  transaction, and Postgres applies them in one transaction under
  `pg_advisory_xact_lock`. A failed migration rolls back completely.
- SQLite now uses an atomic WAL-backed rate-limit window shared by all local
  service processes; filesystem deployments remain process-local by design.
- `SQLiteTokenBudget` and the optional `PostgresTokenBudget` provide injectable,
  atomic durable token budgets for local and horizontally scaled deployments;
  `ScopedTokenBudget` adds explicit graph-capable scope routing, and the
  service wires durable scoped budgets from paired deployment settings.
  Optional provider pricing and cumulative USD ceilings are now enforced by the
  same atomic budget stores; durable active-job quotas can be configured per
  tenant and per graph.
- `SQLiteCircuitBreaker` and the optional `PostgresCircuitBreaker` provide
  shared async breaker state with an atomic half-open probe lease; gateway
  policy and provider-specific breaker tuning remain deployment concerns.
- Runtime modes now fail closed for staging and production: startup requires
  API-key or tenant-key authentication and rejects the process-local filesystem
  repository, rejects credentials shorter than 16 characters, and requires an
  explicit role mapping for every key. Development and test remain explicitly
  permissive.
- The production Compose manifest now defaults to `METHODOS_ENV=production`
  and passes authentication/role configuration through without insecure
  development defaults.
- The runtime Docker image also defaults to `METHODOS_ENV=production`; CI
  asserts that a direct image launch fails without credentials and then
  exercises the protected image path with explicit credentials.
- The primary Compose service now runs with an init process, a bounded
  30-second shutdown window, and a 256-process limit in addition to its
  non-root, read-only filesystem, capability-drop, and constrained-tmpfs
  hardening.
- Optional Prometheus and OTLP Compose ports are host-loopback-only by default;
  external telemetry exposure still requires an explicitly authenticated
  deployment path.
- The default Compose API binding is also host-loopback-only, so external
  traffic requires an intentional authenticated reverse-proxy or load-balancer
  configuration; CI asserts all four default host bindings remain loopback-only.
- CI executes the production Compose import path with empty credentials and
  requires the expected startup failure, then verifies that a strong key with
  an explicit role mapping starts successfully.
- HTTP body reads now have a finite, configurable per-chunk timeout and return
  a stable `408 request_timeout` response for slow clients; reverse-proxy
  timeout and disconnect propagation remain deployment-specific.

## Open issues

### Runtime and API

1. REST evolution now accepts an injected host-owned `EvolutionRunner`, returns
   a queued job contract, supports authenticated status polling, and exposes a
   fail-closed `Idempotency-Key` capability for runners that guarantee
   deduplication; the default app still returns 501 without a durable runner,
   and production scheduler ownership, external-runner tenant capability, and
   alert-threshold tuning remain open;
   starter queue and worker alerts are now versioned; scheduler ownership and
   lease duration remain deployment-tuning responsibilities.
2. Distributed rate limiting and durable active-job quotas are implemented for
   Postgres and SQLite backends; token-cost quotas and shared limiting for
   filesystem deployments remain open.
3. Tenant-key authentication, server-derived tenant identity, and optional
   reader/writer/operator API-key roles now exist; external identity-provider
   integration and role lifecycle management remain open.
4. Tenant graph namespaces are isolated in tenant-key mode; a shared durable
   repository and per-tenant ownership metadata are still required for
   horizontal deployments.
5. Runtime mode validation now rejects unauthenticated staging/production
   processes and filesystem persistence there. CORS origins are validated at startup; deployment-specific allowlists still
   need operational review when domains change.
6. The LLM client now enforces its timeout at the application boundary and
   preserves task cancellation, covered by a direct cancellation test. The
   service stops parsing an upload after `http.disconnect`, bounds each body
   read with `METHODOS_BODY_READ_TIMEOUT_SECONDS` and the whole body with
   `METHODOS_BODY_READ_TOTAL_TIMEOUT_SECONDS`, and returns bounded `499`
   or `408` envelopes for immediate and partial-body disconnects in ASGI tests;
   reverse-proxy disconnect propagation and timeout policy remain
   deployment-specific.
7. Error responses use a documented envelope with stable codes and request IDs.
   The service rejects oversized declared and streamed request bodies with a
   bounded `413` response; reverse-proxy limits remain an additional perimeter
   control.
8. Service configuration parsing now rejects malformed, negative, NaN, and
   infinite numeric values, incomplete pricing budgets, and readiness-probe
   failures with explicit tests; the full suite with Postgres reports 99%
   branch coverage of `methodos/` against the 95% gate.

### Persistence and data integrity

9. Graph revisions and compare-and-swap updates now prevent stale HTTP writers
   across filesystem, SQLite, and Postgres repositories; SQLite has regression
   coverage for independent repository instances and four concurrent OS
   processes. Filesystem multi-process contention remains intentionally outside
   its development-only deployment boundary.
10. Postgres support is implemented as an optional pooled backend with local
   and CI integration coverage; managed Postgres backups and restore drills
   remain operational responsibilities.
11. Migration infrastructure is implemented for forward-only SQL upgrades;
    no schema version 2 migration is currently needed or defined.
12. Filesystem trajectory appends are not a multi-process journal and should
    remain development-only.
13. SQLite backup creation and verification are available, and the recovery
    runbook now defines RPO/RTO evidence, separate-destination restore drills,
    canary verification, and readiness checks. GitHub Actions now runs the
    SQLite canary drill weekly and on demand; retention policy and managed-
    Postgres drill execution remain deployment responsibilities.
    Snapshot tags are validated consistently before filesystem, SQLite, and
    Postgres persistence, with a regression test covering the SQLite boundary.
14. Filesystem JSON graph/trajectory corruption now raises a stable error and
    preserves the bad record under `corrupt/`; SQLite corruption is classified
    and now supports a non-overwriting `restore-backup` workflow that verifies
    the source and published destination.

### LLM and evolution

15. Provider retry classification now maps LiteLLM's transient connection,
    throttling, gateway, and server exception classes separately from
    permanent client/auth/request classes, then falls back to status codes;
   numeric and HTTP-date `Retry-After` hints are honored within the configured maximum
   backoff, and the configured LLM timeout covers the complete retry operation;
   provider-specific policy tuning remains open. An ordered failover client
   provides an application-level fallback strategy.
16. Local and optional shared SQLite/Postgres circuit breakers now protect
    workers from retry storms with an atomic half-open probe; shared gateway
    policy and provider-specific breaker tuning remain open.
17. Injectable per-client/tenant token budgets now enforce estimated input and
    cumulative request limits before each dispatched attempt, after the
    circuit check: retries are charged, requests shed by an open circuit are
    not. `ScopedTokenBudget` adds an
    explicit graph-capable scope routed through the polymorphic LLM contract;
    SQLite-backed durable accounting and Postgres-backed accounting remain
    available; paired deployment settings now wire scoped budgets into the
    default service LLM. Optional pricing-aware USD ceilings are supported when
    the deployment supplies a reviewed provider/model price table.
18. Evolution round decisions are now durably auditable across supported
    repositories; human approval, identity, and promotion policy are still
    open.
19. Backend snapshot restore now provides revision-safe graph rollback, and the
    authenticated snapshot action is revision-guarded; approval records, human
    identity, and promotion workflow are still open.
20. Live provider tests are skipped without API credentials.

### Observability and operations

21. Request metrics, OTEL spans, and structured completion events are now
    correlated with the request ID; exporter and retention policy remain
    deployment responsibilities.
22. HTTP, repository-boundary, and LLM spans are instrumented; low-cardinality
    LLM attempt outcome counters are exported through `/metrics`. Prometheus
    and OpenTelemetry Collector configuration syntax are now validated in CI;
    collector deployment and exporter compatibility remain operational
    responsibilities.
23. Baseline SLOs, starter alert thresholds, and an incident runbook are now
    versioned in `docs/operations.md` and `docker/prometheus-rules.yml`;
    dashboard ownership, paging, retention, and error-budget policy remain
    deployment responsibilities; a starter dashboard is versioned in
    `docker/grafana-dashboard.json`.
24. Concurrent SQLite reader/CAS-writer and Postgres transactional tests now
   cover independent repository instances, basic contention, concurrent job
   claiming, and a parallel HTTP smoke test plus deterministic worker fault
   injection. A bounded duration-based HTTP soak probe is available for local
   and deployment checks; long-duration load, chaos, file-corruption, and
   broader cancellation tests remain open.
25. CI scans the Docker image; tagged releases now scan the exact immutable
   GHCR digest before publishing the manifest and keyless signature, then
   verify that digest against the exact release workflow identity. A checked-in
   verifier validates the manifest and expected release identity before
   publication. Registry retention and independent verification of the Cosign
   signature remain operational controls.

### Delivery and governance

26. Release tags are validated and published automatically; the release
    workflow runs Python quality gates and the Astro build/audit before
    publication, and Dependabot tracks Python, npm, and GitHub Actions
    updates. Contributor and security-reporting policy is now versioned, while
    protected-branch review enforcement and human review of dependency changes
    remain repository-governance responsibilities.
27. Changelog and compatibility policy are documented in `CHANGELOG.md` and
    `docs/compatibility.md`; each future schema version still requires a
    reviewed migration and data-model compatibility tests.
28. The redesigned site is deployed and publicly verified at the GitHub Pages
    URL.
29. Browser regression smoke tests, axe-core accessibility-budget checks, and
    product-page plus branded 404 visual snapshots run in CI for desktop and
    mobile; broader page coverage should be added if the site grows.

## Remediation plan

### Phase 1 — release gate

- Done: Astro migration, GitHub Pages deployment, responsive product redesign,
  logo, browser smoke tests, axe-core checks, visual snapshots, SBOM,
  vulnerability scanning, coverage, Google-style linting, enforced formatting,
  typing across package/evaluation/example code, and container gates.
- Remaining: add broader multi-page visual coverage if the site grows beyond
  the current product page and branded 404 route; require branch protection
  and review ownership in repository settings.

### Phase 2 — service contract

- Done: stable error envelope, API-key authentication and roles, CORS
  validation, shared SQLite/Postgres rate-limit windows, tenant namespaces,
  tenant-aware jobs, active-job admission quotas, idempotency, and queued
  evolution status polling.
- Remaining: integrate an external identity provider, manage key/role
  lifecycle, review provider/model price tables for scoped graph-level cost
  budgets,
  and make production scheduler
  ownership explicit for each deployment.

### Phase 3 — durable data layer

- Done: forward-only migrations, revision-safe CAS, SQLite backup creation,
  verification and non-overwriting restore, snapshot restore, filesystem
  corruption quarantine, SQLite/Postgres integration paths, and a versioned
  RPO/RTO and restore-drill contract.
- Remaining: configure retention and execute managed-Postgres restore
  procedures; filesystem multi-process contention remains out of scope because
  filesystem persistence is development-only.

### Phase 4 — dependable intelligence

- Done: provider error classification, bounded retries, failover, local and
  shared circuit breakers, cancellation propagation, durable and scoped token budgets,
  audit events, snapshots, and revision-safe rollback.
- Remaining: add provider-SDK-specific mappings and maintain provider/model
  price-table review,
  human approval/identity records, signed release promotion, and explicit
  policy for which tenant may promote a graph.

### Phase 5 — operations

- Done: request-correlated structured logs, OTEL spans, Prometheus metrics,
  SLOs, alert rules, starter Grafana dashboard, Prometheus and Collector syntax validation, runbook,
  fault-injection tests, container signing/attestation, and executable release-
  manifest verification.
- Remaining: assign dashboard/paging ownership, define retention and
  error-budget policy, run long-duration load/chaos tests beyond the bounded
  soak probe, exercise
  reverse-proxy disconnect behavior, enable credentialed live-provider suites,
  and independently verify release signatures.

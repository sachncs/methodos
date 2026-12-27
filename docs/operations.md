# Operations baseline

This is the minimum operational contract for a Methodos deployment. Values are
starting SLOs and should be tuned after observing representative traffic.

## SLOs

- Availability: 99.9% successful HTTP responses over a rolling 30-day window,
  excluding intentional 4xx responses and planned maintenance.
- Latency: 95th-percentile HTTP latency below one second over five minutes for
  requests that do not wait on an external evolution job.
- Provider reliability: fewer than 20% failed LLM attempts over a rolling
  five-minute window.
- Recovery: restore a verified SQLite backup or promote a healthy Postgres
  replica within the deployment's documented recovery-time objective.

The first three signals are emitted by `/metrics` and have starter alert rules
in [`docker/prometheus-rules.yml`](../docker/prometheus-rules.yml). A starter
Grafana dashboard is available at
[`docker/grafana-dashboard.json`](../docker/grafana-dashboard.json); import it
with a Prometheus datasource selected for `${DS_PROMETHEUS}`. Alert delivery,
paging ownership, retention, and error-budget burn calculations are deployment
responsibilities.

When a host configures `EvolutionJobWorker`, the same endpoint emits queue
backlog and worker-heartbeat signals. Enable the evolution alerts only for
deployments that run a worker; the REST service alone intentionally does not
claim to execute queued jobs.

## Metrics

`GET /metrics` serves the Prometheus registry without authentication. The
names are a contract: `tests/test_metrics_contract.py` fails if a metric used
by the alert rules or the dashboard disappears.

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `methodos_http_requests_total` | counter | `method`, `status` | HTTP requests handled, including middleware rejections; `method` is a standard method (`GET`, `HEAD`, `POST`, `PUT`, `PATCH`, `DELETE`, `OPTIONS`) or `other` |
| `methodos_http_request_duration_seconds` | histogram | `method` | HTTP request latency, with the same bounded `method` label |
| `methodos_auth_failures_total` | counter | `reason` (`unauthorized`, `forbidden`) | Authentication and authorization failures |
| `methodos_llm_attempts_total` | counter | `model`, `outcome` (`started`, `succeeded`, `failed`, `timeout`, `circuit_open`, `budget_rejected`) | LLM provider attempts |
| `methodos_evolution_jobs` | gauge | `state` (`queued`, `running`, `failed`) | Job queue depth, when `ApiApplication` has a job store: the `job_store` argument, or the store of a `StoreBackedEvolutionRunner` |
| `methodos_evolution_worker` | gauge | `state` (`running`, `consecutive_errors`, `last_heartbeat`) | Worker liveness, when a worker is passed to `ApiApplication` |

Labels never contain request IDs, tenant IDs, graph IDs or secrets.

## Structured log events

Logs go to standard error through `LoggingConfigurator`. Set
`METHODOS_LOG_FORMAT=json` in production to get one JSON object per line, and
`METHODOS_LOG_LEVEL` to choose the level (`INFO` by default). Every record has
`event`, `log_level`, `logger` and an ISO-8601 UTC `timestamp`, plus the
bound context:

| Context field | Bound by | Present on |
|---|---|---|
| `request_id`, `method`, `path` | `RequestHardeningMiddleware` | every log line written while a request is handled |
| `tenant_id` | `RequestHardeningMiddleware` after authentication | authenticated requests |
| `graph_id` | the graph and evolution routes | requests for one graph |
| `job_id` | the job routes, and `EvolutionJobWorker` while a job runs (with `graph_id` and `tenant_id`) | job status requests and job execution |

The events below are the ones to alert or search on.
`tests/test_log_events.py` checks that the storage, job, LLM and request
events are emitted with their fields.

| Area | Events |
|---|---|
| HTTP | `http_request_completed`, `http_request_rejected` (`status_code`, `code`), `request_failed_unexpectedly`, `readiness_probe_failed`, `service_started`, `service_stopped` |
| Graph storage | `graph_created`, `graph_saved`, `graph_revision_conflict`, `graph_snapshotted`, `graph_restored`, `graph_rolled_back`, `trajectory_appended`, `evolution_event_appended`, `corrupt_record_quarantined`, `storage_opened` |
| SQLite and Postgres | `sqlite_backup_created`, `sqlite_backup_verified`, `sqlite_backup_restored`, `postgres_pool_opened`, `postgres_pool_closed`, `postgres_schema_setup_failed`, `rate_limit_consumed` |
| LLM | `llm_attempt_started`, `llm_attempt_succeeded`, `llm_attempt_failed`, `llm_retry_scheduled`, `llm_retries_exhausted`, `llm_request_timed_out`, `llm_provider_failed_over`, `llm_provider_close_failed`, `llm_circuit_open`, `circuit_breaker_opened`, `circuit_breaker_half_opened`, `circuit_breaker_closed`, `token_budget_reserved`, `token_budget_exceeded`, `llm_budget_rejected` |
| Jobs | `evolution_job_created`, `evolution_job_deduplicated`, `evolution_job_queued`, `evolution_job_claimed`, `evolution_job_started`, `evolution_job_succeeded`, `evolution_job_failed`, `evolution_job_retry_scheduled`, `evolution_job_released_after_cancellation`, `evolution_job_release_not_persisted`, `evolution_job_abandoned_claim_failed`, `evolution_job_lease_renewal_failed`, `evolution_job_lease_renewal_exhausted`, `evolution_job_lease_lost`, `evolution_job_leases_recovered`, `evolution_job_quota_exceeded`, `evolution_job_idempotency_conflict`, `evolution_worker_started`, `evolution_worker_stopped`, `evolution_worker_loop_failed` |
| Evolution | `evolution_started`, `evolution_round_started`, `refiner_edits_proposed`, `refiner_edit_dropped`, `candidate_edit_rejected`, `candidate_structure_rejected`, `graph_cycle_repaired`, `mean_score_gate_decided`, `paired_bootstrap_gate_decided`, `evolution_round_accepted`, `evolution_round_rejected`, `rejection_recorded`, `evolution_finished`, `evolution_aborted` (error level with the traceback when a round raises; `graph_id`, `round_index`, `progress_saved`), `evolved_graph_saved`, `rollout_doom_loop_aborted` |
| Inference | `guidance_generated`, `guidance_cache_hit`, `guidance_cache_miss`, `neighborhood_fallback_full_graph`, `adapter_step_completed` (debug) |

Events never include API keys, provider credentials or full prompts.

## Traces

methodos uses the OpenTelemetry API only. Configure an SDK tracer provider
and exporter in the host process to collect spans; without one they are
no-ops.

| Span | Attributes |
|---|---|
| `methodos.http.request` | `http.request.method`, `url.path`, `methodos.request_id` |
| `methodos.storage.<operation>` (for example `methodos.storage.load_graph`) | `methodos.storage.backend`, `methodos.graph_id`, `methodos.outcome` (`ok` or the exception type) |
| `methodos.llm.attempt` | `methodos.llm.model`, `methodos.llm.attempt` |
| `methodos.llm.failover` | `methodos.llm.provider_index`, `methodos.llm.provider_type` |
| `methodos.job.execute` | `methodos.job_id`, `methodos.graph_id`, `methodos.job.attempt`, `methodos.outcome` |
| `methodos.job.renew_lease` | `methodos.job_id` |

## Recovery objectives and drill contract

Every deployment must record these values before accepting production traffic:

| Backend | RPO target | RTO target | Required recovery source |
|---|---|---|---|
| SQLite | backup interval plus the last successful backup age | volume restore plus service readiness | verified `methodos backup` artifact |
| Postgres | provider WAL/backup policy | provider recovery or replica promotion | provider-verified dump/restore or failover drill |

The targets are deployment commitments, not guarantees supplied by the
library. Record the owner, backup location, retention period, last successful
drill timestamp, measured restore duration, and recovered revision alongside
the release record. A drill is successful only when it proves all of the
following:

1. The source artifact is integrity-checked before it is used.
2. Recovery is performed into a separate destination or disposable database;
   the live database is never overwritten during the test.
3. A known canary graph and its latest expected revision can be loaded after
   recovery.
4. The service reaches `/ready` against the recovered store.
5. The measured RPO/RTO is within the deployment's recorded targets.

For SQLite, use the repository drill and record its output:

```bash
uv run python scripts/sqlite_restore_drill.py "$PGRAPH_HOME/methodos.db" \
  --graph-id "$METHODOS_CANARY_GRAPH_ID"
```

For managed Postgres, use the provider's disposable restore or replica
promotion workflow, then run the same canary/readiness checks against the
recovered DSN. Do not mark a provider backup as production-ready solely from
its dashboard status; retain the drill evidence with the release.

## Incident response

1. Check `/health`, `/ready`, `/metrics`, the container logs and the
   `request_id` of failing requests (the `x-request-id` response header)
   before restarting anything.
2. For provider failures, inspect LLM outcome counters and circuit-breaker
   state; failover is ordered and bounded, so do not increase retries during
   an incident without an explicit budget review.
3. For storage failures, stop writers, verify the latest backup, and restore
   to a separate path or database before promotion.
4. For corrupted filesystem records, preserve the generated `corrupt/` file,
   validate the replacement graph, and record the incident before resuming
   writes.
5. Record the triggering alert, request IDs, timeline, mitigation, and a
   follow-up test in the incident log.

## Required deployment checks

- Load the Prometheus rule file and verify alert expressions after every
  metrics-name change.
- Validate and review the dashboard queries after every metrics-name change;
  dashboard panels are intentionally low-cardinality and contain no request
  IDs, tenant IDs, graph IDs, or provider secrets.
- Run the bounded local HTTP load smoke check before release and after major
  service changes:

  ```bash
  uv run python scripts/http_load_smoke.py --requests 1000 --concurrency 25 --rounds 5
  ```

  Record throughput, p95/p99 latency, failure count, and the deployment revision;
  this is a bounded five-round gate. For a bounded local soak, use for example
  `--duration-seconds 60`; both modes enforce a 100,000-request cap. Neither is a
  substitute for a dedicated destructive test environment.
- Run a restore drill at least once per release or according to the service's
  recovery policy. For SQLite, the repository-level drill is:

  ```bash
  uv run python scripts/sqlite_restore_drill.py "$PGRAPH_HOME/methodos.db"
  ```

  Add `--graph-id` when a known canary graph should be read from the reopened
  backup. Managed Postgres providers still require an equivalent provider-side
  dump/restore drill.
- GitHub Actions also runs the SQLite canary drill weekly through
  `.github/workflows/recovery-drill.yml` and supports an explicit
  `workflow_dispatch` run. This verifies the repository's backup and reopen
  path independently of application feature changes; managed-Postgres drills
  still belong to the deployment environment.
- Keep API keys, provider credentials, signing identity, and telemetry export
  credentials outside source control.
- Define dashboard ownership and an error-budget policy before enabling paging
  in production.
- For worker deployments, define the scheduler/process supervisor, set a
  restart policy, and page on `MethodosEvolutionWorkerDown` before accepting
  evolution traffic.

# Deployment

`methodos` ships as one Python package that includes a self-hosted FastAPI
service. Production deployments use the Docker image in `docker/`;
development uses `uv`.

## Requirements

- Python 3.12+ for the runtime
- An LLM API key (OpenAI, Anthropic, Google, or Groq) — set as `OPENAI_API_KEY`
  or the provider-specific equivalent, and choose the matching model with
  `METHODOS_LLM_MODEL` (the default, `gpt-4o-mini`, needs `OPENAI_API_KEY`)
- Optional: `sqlite-vec` for a storage-only vector index that host code can
  write to and query (methodos itself does not use it; node matching is exact)
- Optional: Postgres with `asyncpg` for horizontally scaled service deployments

## Install

methodos is not published on PyPI. Install it from GitHub, with extras as
needed:

```bash
pip install "git+https://github.com/sachncs/methodos"                     # core (SQLite)
pip install "methodos[postgres] @ git+https://github.com/sachncs/methodos" # pooled Postgres repository
pip install "methodos[vec] @ git+https://github.com/sachncs/methodos"      # sqlite-vec storage-only index
```

The `eval` extra (HotpotQA harness) and `dev` extra (test and lint tools) are
meant for a source checkout: `uv sync --all-extras`.

## Environment variables

Storage is configured by `StorageSettings` (`PGRAPH_*`), the service by
`ServiceSettings` and `TokenBudgetSettings` (`METHODOS_*`), and logging by
`LoggingConfigurator`. All of them validate at startup and name the variable
in the error, so a misconfigured process fails before it serves traffic.

| Variable | Default | Purpose |
|---|---|---|
| `PGRAPH_BACKEND` | `sqlite` | `sqlite`, `filesystem`, or `postgres` |
| `PGRAPH_HOME` | `~/.methodos` | data root |
| `PGRAPH_POSTGRES_DSN` | — | required when `PGRAPH_BACKEND=postgres` |
| `PGRAPH_VEC` | `0` | `1` creates a sqlite-vec table in the SQLite database and exposes it as `SQLiteRepository.vector_index`. Storage only: methodos never writes to or queries it, and graph node matching stays exact |
| `PGRAPH_VEC_DIM` | `1536` | embedding dimension when `PGRAPH_VEC=1` |
| `METHODOS_ENV` | `development` for source runs; `production` in the container image and Compose | `development`, `test`, `staging`, or `production`; staging/production fail closed without auth and durable persistence |
| `METHODOS_LLM_MODEL` | `gpt-4o-mini` | LiteLLM model name the service uses for guidance, for example `anthropic/claude-sonnet-4-5` or `groq/llama-3.3-70b-versatile`; set the matching provider key below |
| `OPENAI_API_KEY` | — | required for OpenAI / litellm |
| `ANTHROPIC_API_KEY` | — | for Anthropic via litellm |
| `GOOGLE_API_KEY` | — | for Google via litellm |
| `GROQ_API_KEY` | — | for Groq via litellm |
| `METHODOS_API_KEYS` | — | comma-separated API keys for non-public REST endpoints; list overlapping keys for zero-downtime rotation. The removed single-key `METHODOS_API_KEY` is rejected at startup |
| `METHODOS_API_KEY_ROLES` | — | comma-separated `key=reader|writer|operator` assignments; required for every key in staging/production |
| `METHODOS_TENANT_KEYS` | — | optional comma-separated `tenant:key` pairs; enables tenant isolation. Tenant ids and keys must each be unique |
| `METHODOS_TENANT_ID` | `default` | single-tenant identity when tenant keys are not configured |
| `METHODOS_RATE_LIMIT_PER_MINUTE` | `0` | requests per minute per client address (checked before authentication) and per authenticated API key; Postgres and SQLite use shared windows, filesystem remains per-process; `0` disables it. Behind a reverse proxy, run uvicorn with `--proxy-headers` and `--forwarded-allow-ips` so the client address is the caller's |
| `METHODOS_MAX_BODY_BYTES` | `1048576` | maximum streamed HTTP request body size; oversized requests return `413` |
| `METHODOS_BODY_READ_TIMEOUT_SECONDS` | `10` | maximum wait for each request-body chunk; slow clients receive `408` |
| `METHODOS_BODY_READ_TOTAL_TIMEOUT_SECONDS` | `30` | maximum time to receive the whole request body, so a client cannot trickle chunks to hold a connection; slow uploads receive `408` |
| `METHODOS_CORS_ORIGINS` | — | comma-separated browser origins (`https://app.example.com`); wildcards are rejected |
| `METHODOS_LOG_LEVEL` | `INFO` | minimum log level (`DEBUG`, `INFO`, `WARNING`, ...); `methodos -v` forces `DEBUG` |
| `METHODOS_LOG_FORMAT` | `console` | `console` for key-value text or `json` for one JSON object per line |
| `METHODOS_TOKEN_BUDGET_TOTAL` | — | optional cumulative LLM token ceiling per `tenant:graph` scope; must be paired with input ceiling |
| `METHODOS_TOKEN_BUDGET_INPUT` | — | optional per-request estimated input-token ceiling per `tenant:graph` scope; must be paired with total ceiling |
| `METHODOS_TOKEN_BUDGET_COST_USD` | — | optional cumulative estimated USD ceiling; must be paired with both per-1K token prices |
| `METHODOS_TOKEN_PRICE_INPUT_PER_1K_USD` | — | input-token price used by the cost ceiling |
| `METHODOS_TOKEN_PRICE_OUTPUT_PER_1K_USD` | — | output-token price used by the cost ceiling |

## CLI

```bash
methodos init --graph-id my-graph     # create an empty graph; fails if it exists
methodos init --graph-id my-graph --force   # replace an existing graph
methodos inspect --graph-id my-graph  # show a summary
methodos serve                        # start FastAPI on 127.0.0.1:8000
methodos replay --graph-id my-graph   # print recent trajectories
methodos backup /secure/backups/methodos.db
```

Expected failures (a missing graph, an unreadable or invalid file, a bad
`PGRAPH_*` setting, a corrupt backup) print one `error: ...` line on standard
error and exit with code 1; usage errors exit with code 2.

`methodos eval --benchmark hotpotqa --n 200` runs the HotpotQA harness from a
source checkout with the `eval` extra; see [Evaluation](evaluation.md).

## Hosted Service (REST)

```bash
# Local
uvicorn methodos.service.asgi:app --reload --host 127.0.0.1 --port 8000

# Docker
METHODOS_API_KEYS='replace-with-a-long-key' \
METHODOS_API_KEY_ROLES='replace-with-a-long-key=reader|writer|operator' \
docker compose -f docker/compose.yml up methodos
```

`methodos.service.asgi:app` is the ASGI entry point: importing that module
configures logging from `METHODOS_LOG_LEVEL` and `METHODOS_LOG_FORMAT`, then
builds the service from the environment, so a malformed or unsafe
configuration stops the process before it serves traffic. Importing
`methodos.service` or any of its other modules has no side effects.

The Compose file forwards every `METHODOS_*` variable in the table above, and
the four provider keys, from the shell that runs `docker compose`. To keep
them in a file instead, pass it with
`docker compose --env-file /secure/methodos.env -f docker/compose.yml up methodos`.
A variable left unset reaches the container as an empty value, which the
service treats as its documented default. Storage is fixed to
`PGRAPH_BACKEND=sqlite` with `PGRAPH_HOME=/data`; the other `PGRAPH_*`
variables are not forwarded.

The Compose file defaults to `METHODOS_ENV=production` and fails closed until
API keys and explicit role mappings are supplied. For an intentionally
unauthenticated local Compose sandbox, set `METHODOS_ENV=development` explicitly
and do not expose the port beyond the local host.

### Production checklist

- [ ] Set `OPENAI_API_KEY` (or equivalent) in the deployment environment, and
      `METHODOS_LLM_MODEL` when the provider is not OpenAI.
- [ ] Set `METHODOS_API_KEYS` for any non-local deployment; `/health` and
      `/metrics` remain public for probes and scraping.
- [ ] Set `METHODOS_ENV=production` (or `staging`) so startup rejects missing
      authentication and process-local filesystem persistence.
- [ ] Use API and tenant keys with at least 16 characters; shared deployment
      modes reject shorter credentials at startup.
- [ ] For least privilege, set `METHODOS_API_KEY_ROLES` and assign readers,
      writers, and operators explicitly; unspecified keys retain the legacy
      writer role only in development/test. Staging/production reject missing
      role assignments.
- [ ] For multiple tenants, set `METHODOS_TENANT_KEYS` and send the matching
      `X-API-Key`; the server derives the tenant and rejects mismatched
      `X-Tenant-ID` headers. Do not also use shared `METHODOS_API_KEYS` in this mode.
- [ ] For durable graph-scoped LLM quotas, set both token budget variables. Use
      SQLite for a single service process group or Postgres for horizontally
      scaled deployments; filesystem mode rejects this configuration.
- [ ] If spend control is required, set the USD ceiling and both provider price
      variables. Keep the price table aligned with the provider/model contract;
      partial pricing configuration fails startup.
- [ ] Mount a persistent volume at `/data` for `PGRAPH_HOME` (the SQLite
      database lives here).
- [ ] Keep the default API host binding on loopback (`127.0.0.1:8000`). Put an
      authenticated TLS reverse proxy or load balancer in front of it before
      intentionally exposing the service externally.
- [ ] Preserve the Compose runtime hardening: non-root user, read-only root
      filesystem, writable `/data` volume only, dropped Linux capabilities,
      `no-new-privileges`, a constrained `/tmp` tmpfs, an init process, a
      30-second graceful shutdown window, and a 256-process limit.
- [ ] Keep the optional observability profile's Prometheus and OTLP host ports
      bound to loopback, or replace them with an authenticated internal
      network/export path before exposing them outside the host.
- [ ] For multiple service replicas, install `methodos[postgres]`, set
      `PGRAPH_BACKEND=postgres` and `PGRAPH_POSTGRES_DSN`, and run the database
      with managed backups, TLS, pooling limits, and migration review.
      For the included image, build with `--build-arg METHODOS_POSTGRES=1`.
- [ ] If using sqlite-vec, ensure the SQLite build in your image supports
      extensions (most pre-built Python wheels do).
- [ ] Behind a reverse proxy with TLS termination; the service itself is
      plaintext HTTP.
- [ ] Scrape `/health` for liveness and `/ready` for repository readiness.
- [ ] Set `METHODOS_LOG_FORMAT=json`, ship standard error to your log
      aggregator, and index the `request_id`, `tenant_id`, `graph_id` and
      `job_id` fields (see [Operations](operations.md#structured-log-events)).
- [ ] Configure an OpenTelemetry tracer provider/exporter in the deployment
      environment if distributed traces are required; the service emits
      correlated HTTP spans without forcing a vendor.

### Endpoints

The [API reference](api.md#rest-endpoints) has the generated endpoint table;
this one adds the status codes operators see most.

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | — | `{"status": "ok"}` |
| GET | `/ready` | — | `{"status": "ready"}` or 503 |
| GET | `/v1/graphs/{id}` | — | `ProceduralGraph` or 404 |
| POST | `/v1/graphs` | `{id, from_graph_id?}` | `ProceduralGraph` (201) |
| PUT | `/v1/graphs/{id}` | `ProceduralGraph` + `If-Match` revision | updated graph or 409 |
| POST | `/v1/graphs/{id}/guidance` | `{query, trajectory?, window?, guidance_hops?}` | `{guidance}` |
| POST | `/v1/graphs/{id}/evolve` | `{k_rounds}` + optional `Idempotency-Key` | 202 queued / 429 quota exceeded / 501 without runner or idempotency capability |
| GET | `/v1/evolution/jobs/{job_id}` | — | job status / 404 / 501 |
| POST | `/v1/graphs/{id}/snapshot/{tag}` | `If-Match` + operator role | 201 / 404 / 409 |
| POST | `/v1/graphs/{id}/rollback/{tag}` | `If-Match` + operator role | 200 / 404 / 409 |

### Example: request guidance

```bash
curl -sX POST http://localhost:8000/v1/graphs/my-graph/guidance \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "What is the capital of France?",
    "trajectory": [["search", "Paris is the capital"]],
    "window": 3,
    "guidance_hops": 2
  }'
```

## Observability (opt-in)

The `docker/compose.yml` defines a profile `observability` that starts
OpenTelemetry Collector and Prometheus alongside the main service:

```bash
docker compose -f docker/compose.yml --profile observability up
```

This brings up:
- `methodos:8000` (the service)
- `otel-collector:4317` (OTLP gRPC)
- `prometheus:9090` (scrapes `/metrics`).

## Persistence

Default backend: SQLite with WAL mode and FK constraints. WAL allows
concurrent reads during the evolution loop's diagnostic-rollout phase.
Each graph is stored as JSON in the `graphs` body column; trajectories
are stored as JSONL-equivalent in the `trajectories` body column.

To create an atomic, integrity-checked backup of the configured SQLite store:

```bash
methodos backup /secure/backups/methodos-$(date +%Y%m%d%H%M%S).db
```

Schedule this command externally and retain copies according to your policy.
Before a restore, verify an artifact with:

```bash
methodos verify-backup /secure/backups/methodos-20261014090000.db
```

For Postgres, use the managed provider's backup and restore verification.

To restore a verified SQLite backup into a new database without overwriting an
existing path:

```bash
methodos restore-backup /secure/backups/methodos-20261014090000.db /secure/recovery/methodos.db
```

The destination must not already exist. Point the application at the recovered
database only after validating it and completing the appropriate cutover.

### Durable evolution queue

`ApiApplication` never creates a scheduler or worker on its own. A production
host builds a durable runner for the API process and supervises a worker
process separately. The store-backed runner rejects overload atomically per
tenant and per graph (HTTP 429):

```python
import asyncio
from pathlib import Path

from methodos.jobs import (
    EvolutionJob,
    EvolutionJobWorker,
    SQLiteEvolutionJobStore,
    StoreBackedEvolutionRunner,
)
from methodos.service import ApiApplication

# In the container, put the database on the /data volume.
jobs = SQLiteEvolutionJobStore(Path("evolution-jobs.db"))
runner = StoreBackedEvolutionRunner(jobs, max_active_jobs=16, max_active_jobs_per_graph=2)
app = ApiApplication.from_env(evolution_runner=runner).build()  # API process


class EngineExecutor:
    """Host-provided EvolutionJobExecutor: run EvolutionEngine for the job's graph."""

    async def execute(self, job: EvolutionJob) -> None:
        print(f"evolve {job.graph_id} for {job.k_rounds} rounds")


worker = EvolutionJobWorker(jobs, EngineExecutor(), max_attempts=3, lease_seconds=300.0)
print(asyncio.run(worker.run_once()))  # False: no job was queued
# The worker process runs: asyncio.run(worker.run_forever(stop_event))
```

Use `PostgresEvolutionJobStore` for horizontally scaled deployments. Pass the
worker to `ApiApplication(evolution_worker=...)` in the process that owns it to
export its liveness through `/metrics`. The API process should not run LLM
work inline.

## Schema migrations

Graph documents have `schema_version: Literal[1]`. SQLite and Postgres
repositories run a forward-only `MigrationRunner` at startup; no data
migration exists yet, and 0.2.0 needs none (see
[Compatibility](compatibility.md)). Do not edit production databases by hand.

## Scaling

Single-process by default. SQLite is suitable for one service instance with a
local persistent volume; do not place the database on NFS or share it between
independent writers. For horizontal scaling, use the transactional Postgres
`Repository` backend, its shared rate-limit store, and a durable tenant-aware
job runner. Tenant-key mode carries the authenticated tenant into graph
namespaces and evolution-job ownership; external identity lifecycle and
deployment policy remain host responsibilities.

The evolution loop is CPU/LLM-bound, not I/O-bound. For multi-tenant
deployments, run one EvolutionEngine per tenant to avoid
rejection-memory collisions.

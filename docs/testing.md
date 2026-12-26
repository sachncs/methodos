# Testing

The local gate is the same as CI. Run it from the repository root before every
commit:

```bash
uv sync --all-extras
uv run ruff check .
uv run lint-imports
uv run xenon --max-absolute C --max-modules A --max-average A methodos
uv run ruff format --check methodos tests scripts eval/hotpotqa/*.py examples
uv run mypy methodos tests scripts eval/hotpotqa/*.py examples
uv run pytest -q --cov=methodos --cov-fail-under=95
```

`pytest` measures branch coverage of `methodos/` and fails below 95%. The
Postgres backends count toward that total, so measure it with a Postgres
database (next section); without one, the Postgres tests skip and the total
is lower.

## What the suite checks

| Area | Where |
|---|---|
| Domain, adapter, guidance, evolution | `tests/domain/`, `tests/evolution/`, `tests/test_adapter.py`, `tests/test_guidance.py`, `tests/test_evolution.py` |
| Property-based tests (Hypothesis) | `tests/properties/` and the Hypothesis tests in the module suites |
| Storage backends | `tests/storage/`, `tests/test_postgres.py`, `tests/test_backends.py` |
| LLM client, budgets and breakers | `tests/test_llm.py`, `tests/test_live_llm.py` (opt-in) |
| Jobs and workers | `tests/test_jobs.py` |
| Service | `tests/service/` |
| CLI | `tests/test_cli.py` |
| Golden snapshots: REST contract, CLI output, persisted records, backups | `tests/golden/` (syrupy) |
| Public API and protocol list | `tests/test_public_api.py` |
| Code conventions | `tests/conventions/test_code_conventions.py` |
| Metrics used by alerts and dashboards | `tests/test_metrics_contract.py` |
| Required structured log events | `tests/test_log_events.py` |
| Evaluation pipeline on a fixture | `tests/eval/`, `tests/test_eval_hotpotqa.py` (need the `eval` extra) |
| Gate simulation, restore drill, load smoke, release manifest | `tests/test_gate_simulation.py`, `tests/test_sqlite_restore_drill.py`, `tests/test_http_load_smoke.py`, `tests/test_release_manifest.py` |

## Postgres integration tests

Postgres tests skip unless `METHODOS_POSTGRES_TEST_DSN` is set. This starts a
disposable container and runs the whole suite, so the coverage gate is
meaningful:

```bash
container_name="methodos-test-postgres-$$"
docker run --detach --rm --name "$container_name" \
  --env POSTGRES_USER=methodos \
  --env POSTGRES_PASSWORD=methodos \
  --env POSTGRES_DB=methodos \
  --publish 55432:5432 postgres:16

METHODOS_POSTGRES_TEST_DSN=postgresql://methodos:methodos@127.0.0.1:55432/methodos \
  uv run pytest -q --cov=methodos --cov-fail-under=95

docker stop "$container_name"
```

Any reachable Postgres server works; the DSN just has to point at a database
the tests may create tables in. To run only the Postgres tests, turn off the
coverage gate, because a subset cannot reach the repository-wide total:

```bash
METHODOS_POSTGRES_TEST_DSN=postgresql://methodos:methodos@127.0.0.1:55432/methodos \
  uv run pytest -q -m postgres --no-cov
```

CI runs a Postgres service and the whole suite with the DSN set.

## Conventions and golden snapshots

`tests/conventions/test_code_conventions.py` requires zero violations of the
naming and structure rules in [Engineering principles](engineering.md) across
`methodos/`, `eval/`, `scripts/`, `examples/` and `tests/`. List them with:

```bash
uv run python -m tests.conventions.checker
```

The golden snapshots in `tests/golden/` pin the REST responses (including
tenant prefixes, idempotency and rate-limit headers), CLI output, persisted
records and the backup round trip. A failing snapshot means behaviour changed.
If the change is intended, regenerate and explain the diff in the commit:

```bash
uv run pytest tests/golden --snapshot-update
```

## Writing tests

- Write tests as classes. Put fixtures on the class, or on a shared base class
  in `tests/support/`, never as module-level functions.
- Inherit `tests.support.base.MethodosTestCase` in any test class that
  configures logging. Every CLI command calls `LoggingConfigurator.configure()`,
  and the base class restores the root logger and structlog configuration
  after each test. `tests.support.tracing.TracingTestCase` adds an in-memory
  OpenTelemetry exporter for span assertions.
- Shared test doubles (`ScriptedLLM`, `StaticSolver`, `InMemoryRepository`,
  `SampleGraphs`) live in `tests/conftest.py`.
- Write Hypothesis strategies as `@staticmethod`s with `st.builds` or
  `st.composite`, and state machines as `RuleBasedStateMachine` subclasses
  with `TestCase = Machine.TestCase` at class level.

## Mutation testing

`mutmut` (in the `dev` extra) mutates `methodos/domain` and
`methodos/evolution` to check that the tests catch real faults:

```bash
uv run mutmut run
uv run mutmut results
```

## External-provider tests

Live LLM tests are opt-in and need credentials for a supported provider. They
are not part of the default gate because they cost money and depend on the
provider being up. Run them on purpose, in a controlled environment:

```bash
OPENAI_API_KEY=... uv run pytest -q -m live_llm --no-cov
```

Never commit provider credentials or use production keys for test runs.

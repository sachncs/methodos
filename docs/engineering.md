# Engineering principles

methodos keeps a small, explicit structure: boundaries, substitution points
and failure behaviour should be visible in the code. This page lists the house
rules. Most of them are enforced by tests, so a change that breaks one fails
the build.

## Boundaries

Each package owns one concern (see [Architecture](architecture.md)):

- `methodos.domain` owns the validated graph model, edits and pure graph
  algorithms. It does no I/O and imports nothing else from `methodos`.
- `methodos.guidance` and `methodos.adapter` own runtime inference around a
  host `Solver`.
- `methodos.evolution` owns Algorithm 1 and nothing else: persistence,
  scoring and action execution are injected.
- `methodos.llm` owns provider I/O: timeouts, bounded output, retries, token
  budgets and circuit breakers.
- `methodos.storage` owns durable persistence behind the `Repository`,
  `RateLimiter` and `BackupStore` protocols.
- `methodos.jobs` owns durable evolution-job records behind `JobStore`, plus
  `EvolutionJobWorker`. The host chooses the queue and runs the worker.
- `methodos.service` owns HTTP: DTOs, authentication, request hardening,
  readiness and the error envelope.
- `methodos.cli` owns the command line.

Only `ServiceSettings`, `TokenBudgetSettings`, `StorageSettings` and
`LoggingConfigurator` read environment variables. Everything below them gets
its configuration as constructor arguments.

## Naming

- **No single leading underscore.** No `self._x`, `_helper`, `_CONSTANT` or
  `_Class`. A module's public surface is its `__all__` and the package
  layout, not underscores. Dunders are for language protocols, and a bare `_`
  is fine for a throwaway value.
- **No access to other objects' private names**, including reflection with
  strings (`getattr(obj, "_x")`, `monkeypatch.setattr(module, "_x", ...)`).
- Google Python Style for everything else: `snake_case` functions and
  variables, `PascalCase` classes, `UPPER_SNAKE_CASE` constants, Google
  docstrings on every public module, class and method.

## Structure

- **No free functions, nested functions or lambdas.** Every callable is a
  method, a `@staticmethod` or `@classmethod`, or an object with `__call__`.
  Entry points are objects too: the console script is
  `cli = MethodosCli().typer`, the service is `app = ApiApplication.from_env().build()`,
  and scripts end with
  `if __name__ == "__main__": SqliteRestoreDrill.from_argv().run()`-style
  calls.
- **Classes and dataclasses.** Value objects are frozen, slotted, keyword-only
  dataclasses (`AgentState`, `TrainingStrides`, `RolloutBatch`,
  `StorageSettings`). Pydantic models are used only where data crosses a
  boundary: the persisted graph JSON (`methodos.domain.schema`) and the REST
  DTOs (`methodos.service.models`).
- **Protocol polymorphism.** Each capability is one small `typing.Protocol`
  with several real implementations (`LLMClient`, `TokenBudget`,
  `CircuitBreaker`, `Repository`, `RateLimiter`, `BackupStore`,
  `VectorIndex`, `AcceptanceGate`, `TaskScorer`, `ActionExecutor`, `JobStore`,
  ...). Behaviour that varies by type is a method on the type (for example
  every `Edit` variant implements `apply`), not an `isinstance` chain.
  `tests/test_public_api.py` pins the exported names and the exact list of
  protocols.
- **No shims.** When an API moves or is renamed, the old name is removed in
  the same commit and the break is recorded in `CHANGELOG.md` and
  [Compatibility](compatibility.md). There are no aliases or deprecated
  re-exports.
- **No lazy imports**, with one exception: the `methodos eval` command imports
  the optional `eval` harness inside the command so the core CLI works
  without the `eval` extra.
- **Narrow exceptions.** Catch the specific exceptions a call can raise.
  `except Exception` is kept only where a boundary must contain any failure
  (the LLM retry loop, the job worker loop, the readiness probe, connection
  cleanup), and it either logs or re-raises.

## Logging

- Every module logs through `structlog.get_logger(__name__)`.
- Every state change emits an event: a `snake_case` event name plus key-value
  context, for example
  `logger.info("graph_saved", backend="sqlite", graph_id=graph.id, revision=revision)`.
- Never log secrets, API keys or full prompts.
- Request-scoped context (`request_id`, `tenant_id`, `graph_id`, `job_id`) is
  bound with `structlog.contextvars` at the boundary, not passed through
  every call.
- `tests/test_log_events.py` asserts that the events operators rely on are
  emitted with their context. [Operations](operations.md) lists them.

## Reliability rules

- Validate untrusted identifiers before they reach a path or a query
  (`StorageComponent.validate`, `RequestValidator`).
- Write atomically: temporary file plus rename on the filesystem,
  transactions in SQLite and Postgres.
- Bound every external call by a timeout, an output budget and a retry count
  (`RetryPolicy`). Use a `TokenBudget` for tenant-scoped LLM limits instead of
  relying on provider limits alone.
- Use revisions for concurrent writes (`save_graph_if_revision`, `If-Match`).
- Keep liveness (`/health`) and readiness (`/ready`) separate.
- Return stable HTTP status codes and error codes for malformed input and
  conflicts.
- Fail closed: staging and production refuse to start without
  authentication, explicit roles and durable storage.

## Enforcement

| Rule | Check |
|---|---|
| Naming and structure (underscores, free and nested functions, lambdas, private access) | `tests/conventions/test_code_conventions.py` requires zero violations in `methodos/`, `eval/`, `scripts/`, `examples/` and `tests/`. List them with `uv run python -m tests.conventions.checker`. |
| Public API and protocol list | `tests/test_public_api.py` |
| REST contract, CLI output and persisted formats | Golden snapshots in `tests/golden/` (syrupy) |
| Metrics used by alerts and dashboards | `tests/test_metrics_contract.py` |
| Log events | `tests/test_log_events.py` |
| Docs match the code: symbols, paths, links, paper-labelled scores, runnable samples, generated API page | `tests/docs/test_doc_references.py` and `uv run python scripts/doc_reference_check.py check` |
| Lint, format, docstrings | `ruff check`, `ruff format --check` (Google pydocstyle) |
| Types | `mypy --strict` over `methodos`, `tests`, `scripts`, `eval/hotpotqa` and `examples` |
| Coverage | `pytest --cov-fail-under=95` with branch coverage, Postgres included |

[Testing](testing.md) has the commands.

## Tests

- Tests are classes. Fixtures are methods on the class or on a base class,
  not module-level functions.
- A test class that configures logging (any CLI command does) inherits
  `tests.support.base.MethodosTestCase`. Its autouse fixture saves and restores
  the root logger and the structlog configuration, so one test's DEBUG setting
  does not leak into the next.
- Hypothesis strategies are `@staticmethod`s built with `st.builds` or
  `st.composite`. State machines are `RuleBasedStateMachine` subclasses, with
  `TestCase = Machine.TestCase` at class level.
- Golden snapshots pin behaviour that users and operators depend on. When a
  change alters one on purpose, regenerate with
  `uv run pytest tests/golden --snapshot-update` and explain the diff in the
  commit message.

## Commits and parallel work

Work lands directly on `master` as small atomic commits. There are no feature
branches, worktrees or co-author trailers. Every commit leaves all checks
green and has a Conventional Commit subject (`feat:`, `fix:`, `refactor:`,
`test:`, `docs:`, `build:`, `ci:`).

Large changes such as the 0.2.0 refactor are split among several agents
working on the same tree at once:

- Each agent owns an explicit list of paths and never edits outside it.
  Anything it needs elsewhere goes back to the orchestrator as a requested
  edit.
- Agents never commit. After each green step they save a snapshot of the
  paths they own.
- The orchestrator reviews each snapshot, runs the full gate and commits it
  as one logical change.

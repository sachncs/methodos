# Contributing to Methodos

Thank you for helping improve Methodos. Changes must preserve durable-data
compatibility, tenant isolation, and the failure behaviour described in the
[production-readiness audit](docs/production-readiness.md). Public API changes
are allowed while the project is at 0.x, but they are made outright (no
compatibility shims or aliases) and recorded in [CHANGELOG.md](CHANGELOG.md)
and [docs/compatibility.md](docs/compatibility.md).

## Local checks

Install the locked development environment and run the same checks as CI:

```bash
uv sync --frozen --all-extras
uv run ruff check .
uv run lint-imports
uv run xenon --max-absolute C --max-modules A --max-average A methodos
uv run ruff format --check methodos tests scripts eval/hotpotqa/*.py examples
uv run mypy methodos tests scripts eval/hotpotqa/*.py examples
uv run pytest
uv run python scripts/doc_reference_check.py check
cd site && npm ci && npm run build && npm run test:e2e
```

What each gate enforces:

- **Zero convention violations.** `tests/conventions/test_code_conventions.py`
  fails on any violation of the naming and structure rules below, anywhere in
  `methodos/`, `eval/`, `scripts/`, `examples/` or `tests/`. There is no
  allowance or ratchet. List violations with
  `uv run python -m tests.conventions.checker`.
- **Layering.** `lint-imports` checks the import-linter contracts in
  `pyproject.toml`: `domain` imports no other `methodos` package, and
  `storage`, `llm` and `jobs` never import `service` or `cli`.
- **Complexity.** `xenon` fails on any function above rank C, or on modules
  and averages above rank A.
- **Types and style.** `mypy --strict`, ruff with Google docstrings.
- **Coverage.** 95% branch coverage of `methodos/`, Postgres included.
- **Docs.** `docs/api.md` is regenerated from docstrings and must be current;
  every symbol, path and link in the docs must resolve, and every Python
  sample must run (see [docs/testing.md](docs/testing.md#documentation-checks)).
  After changing a public name or docstring, run
  `uv run python scripts/doc_reference_check.py generate` and commit
  `docs/api.md` with the change.
- **Mutation testing.** `uv run mutmut run` mutates `methodos/domain` and
  `methodos/evolution`; run it when you change either package, and add tests
  for surviving mutants.

The coverage gate counts the Postgres backends, so CI runs the suite against a
Postgres service. To measure the same total locally, start a disposable
Postgres (any local server works) and export its DSN:

```bash
docker run --rm -d -p 5432:5432 -e POSTGRES_USER=methodos \
  -e POSTGRES_PASSWORD=methodos -e POSTGRES_DB=methodos postgres:16
export METHODOS_POSTGRES_TEST_DSN=postgresql://methodos:methodos@localhost:5432/methodos
uv run pytest --cov=methodos --cov-fail-under=95
```

Without the DSN the Postgres tests skip and the reported total is lower.

When changing persistence, authentication, request handling, workers, or
deployment files, add a regression test for the failure mode and update the
relevant runbook or compatibility note.

## Golden snapshots

`tests/golden/` pins the REST contract (including tenant prefixes,
idempotency and rate-limit headers), CLI output, persisted records and the
backup round trip with syrupy. A failing snapshot means behaviour changed. If
the change is intended, regenerate the snapshots and explain every diff in the
commit message:

```bash
uv run pytest tests/golden --snapshot-update
```

Never update snapshots to silence a failure you have not explained.

## Design and naming

Read [docs/engineering.md](docs/engineering.md) before changing core code. The
structural rules are enforced by the convention test:

- No names with a single leading underscore: no `self._x`, `_helper` or
  `_CONSTANT`. The public surface of a module is declared by `__all__` and the
  package layout, not by underscores. Dunders are reserved for language
  protocols.
- No module-level functions, nested functions or lambdas. Behaviour lives in
  classes: methods, `@staticmethod`/`@classmethod`, or callable objects with
  `__call__`. Entry points are objects (`cli = MethodosCli().typer`).
- No access to other objects' private attributes and no reflection on private
  names, including `monkeypatch.setattr(module, "_name", ...)`.
- Value objects are frozen, slotted dataclasses; Pydantic models are used at
  I/O boundaries (persisted graph JSON and the REST API).
- Prefer one small `Protocol` per capability with several polymorphic
  implementations over `isinstance` dispatch. `tests/test_public_api.py` pins
  the exported names and the list of protocols; update it deliberately.
- Follow the Google Python Style Guide for docstrings, typing and imports.
- Log every state change with a `structlog` event (`snake_case` event name plus
  key-value context). Add events operators rely on to
  `tests/test_log_events.py`.

## Tests

- Tests are classes; fixtures are methods on the class or on a base class in
  `tests/support/`, never module-level functions.
- A test class that configures logging (every CLI command does) inherits
  `tests.support.base.MethodosTestCase`, which restores the root logger and
  the structlog configuration after each test.
- Hypothesis strategies are `@staticmethod`s using `st.builds` or
  `st.composite`; state machines are `RuleBasedStateMachine` subclasses with
  `TestCase = Machine.TestCase` at class level.

## Commits

Work lands directly on `master` as small atomic commits, each leaving every
check above green. There are no feature branches, worktrees or co-author
trailers. Use Conventional Commit subjects that match the history (`feat:`,
`fix:`, `refactor:`, `test:`, `docs:`, `build:`, `ci:`), explain operational
impact in the body, and include test evidence. Schema or API changes must
update [docs/compatibility.md](docs/compatibility.md) and
[CHANGELOG.md](CHANGELOG.md). Security-sensitive changes should explain
authentication, authorization, secret-handling, and rollback implications.

Large changes may be split among several agents working on the same tree:
each owns an explicit list of paths, never commits, and saves a snapshot of its
paths after every green step; the maintainer reviews each snapshot, runs the
gates and commits it as one logical change. See
[docs/engineering.md](docs/engineering.md#commits-and-parallel-work).

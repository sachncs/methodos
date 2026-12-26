# Contributing to Methodos

Thank you for helping improve Methodos. Changes must preserve durable-data
compatibility, tenant isolation, and the failure behaviour described in the
production-readiness audit. Public API changes are allowed while the project is
at 0.x, but they are made outright (no compatibility shims or aliases) and
recorded in [CHANGELOG.md](CHANGELOG.md).

## Local checks

Install the locked development environment and run the same checks as CI:

```bash
uv sync --frozen --all-extras
uv run ruff check .
uv run ruff format --check methodos tests scripts eval/hotpotqa/*.py examples
uv run mypy methodos tests scripts eval/hotpotqa/*.py examples
uv run pytest
cd site && npm ci && npm run build && npm run test:e2e
```

The 95% branch-coverage gate counts the Postgres backends, so CI runs the suite
against a Postgres service. To measure the same total locally, start a
disposable Postgres (any local server works) and export its DSN:

```bash
docker run --rm -d -p 5432:5432 -e POSTGRES_USER=methodos \
  -e POSTGRES_PASSWORD=methodos -e POSTGRES_DB=methodos postgres:16
export METHODOS_POSTGRES_TEST_DSN=postgresql://methodos:methodos@localhost:5432/methodos
uv run pytest --cov=methodos --cov-fail-under=95
```

Without the DSN the Postgres tests skip and the reported total is lower.

When changing persistence, authentication, request handling, workers, or
deployment files, add a regression test for the failure mode and update the
relevant runbook or compatibility note. The golden snapshots in `tests/golden/`
pin the REST contract, CLI output and persisted formats; if a change alters
them intentionally, regenerate with `uv run pytest tests/golden --snapshot-update`
and explain the diff in the commit message.

## Design and naming

Read [docs/engineering.md](docs/engineering.md) before changing core code. The
structural rules are enforced by `tests/conventions/test_code_conventions.py`
(run `uv run python -m tests.conventions.checker` to list violations):

- No names with a single leading underscore: no `self._x`, `_helper` or
  `_CONSTANT`. The public surface of a module is declared by `__all__` and the
  package layout, not by underscores. Dunders are reserved for language
  protocols.
- No module-level functions, nested functions or lambdas. Behaviour lives in
  classes: methods, `@staticmethod`/`@classmethod`, or callable objects with
  `__call__`. Entry points are objects (`cli = MethodosCli().typer`).
- No access to other objects' private attributes and no reflection on private
  names.
- Value objects are frozen, slotted dataclasses; Pydantic models are used at
  I/O boundaries (persisted graph JSON and the REST API).
- Prefer one small `Protocol` per capability with several polymorphic
  implementations over `isinstance` dispatch.
- Follow the Google Python Style Guide for docstrings, typing and imports.
- Log every state change with `structlog` events (`snake_case` event name plus
  key-value context).

## Commits

Work lands directly on `master` as small atomic commits, each leaving every
check above green. Use Conventional Commit subjects that match the history
(`feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `build:`, `ci:`), explain
operational impact in the body, and include test evidence. Schema or API
changes must update [docs/compatibility.md](docs/compatibility.md) and
[CHANGELOG.md](CHANGELOG.md). Security-sensitive changes should explain
authentication, authorization, secret-handling, and rollback implications.

"""Integration tests for the durable shared-state backends.

The Postgres classes run against a real server and skip unless
`METHODOS_POSTGRES_TEST_DSN` is set. `TestSQLiteCircuitBreaker` needs no
server: it runs the same breaker transition script as the Postgres breaker so
both durable implementations are held to one contract. `TestInMemoryCircuitBreaker`
holds the process-local breaker to that contract too.
"""

from __future__ import annotations

import asyncio
import importlib
import os
from collections.abc import AsyncIterator
from pathlib import Path
from types import ModuleType
from uuid import uuid4

import pytest

from methodos.domain.schema import Node, ProceduralGraph
from methodos.jobs import (
    EvolutionJob,
    EvolutionJobCounts,
    JobIdempotencyConflictError,
    JobLeaseLostError,
    JobNotFoundError,
    JobQuotaExceededError,
    PostgresEvolutionJobStore,
)
from methodos.llm import (
    BudgetExceededError,
    CircuitBreaker,
    InMemoryCircuitBreaker,
    PostgresCircuitBreaker,
    PostgresTokenBudget,
    SQLiteCircuitBreaker,
    TokenPricing,
)
from methodos.storage import (
    EvolutionEvent,
    GraphAlreadyExistsError,
    GraphRevisionConflictError,
    PostgresRepository,
    Task,
    Trajectory,
)

POSTGRES_DSN = os.environ.get("METHODOS_POSTGRES_TEST_DSN", "")
TEST_PREFIX = "pytest-"
RECOVERY_SECONDS = 0.2
RECOVERY_WAIT_SECONDS = 0.3
requires_postgres = pytest.mark.skipif(
    not POSTGRES_DSN, reason="METHODOS_POSTGRES_TEST_DSN is not set"
)


class PostgresAdmin:
    """Direct SQL access used to arrange and clean up integration state.

    The backends under test own their pools privately, so tests open their
    own short-lived connections instead of reaching into backend internals.

    Attributes:
        dsn: Connection string of the integration database.
    """

    def __init__(self, dsn: str) -> None:
        """Store the DSN without opening a connection.

        Args:
            dsn: Connection string of the integration database.
        """
        self.dsn = dsn

    @staticmethod
    def driver() -> ModuleType:
        """Return the optional asyncpg driver module.

        Returns:
            The imported `asyncpg` module.
        """
        return importlib.import_module("asyncpg")

    def read_only_dsn(self) -> str:
        """Return a DSN whose sessions reject every write and DDL statement.

        Returns:
            The integration DSN with `default_transaction_read_only=on`.
        """
        separator = "&" if "?" in self.dsn else "?"
        return f"{self.dsn}{separator}default_transaction_read_only=on"

    async def execute(self, query: str, *args: object) -> str:
        """Run one statement on a fresh connection.

        Args:
            query: SQL statement with `$n` placeholders.
            *args: Values bound to the placeholders.

        Returns:
            The server status string, such as `DELETE 1`.
        """
        connection = await self.driver().connect(dsn=self.dsn)
        try:
            return str(await connection.execute(query, *args))
        finally:
            await connection.close()

    async def fetchval(self, query: str, *args: object) -> object:
        """Return the first column of the first row of a query.

        Args:
            query: SQL query with `$n` placeholders.
            *args: Values bound to the placeholders.

        Returns:
            The scalar result, or `None` when no row matches.
        """
        connection = await self.driver().connect(dsn=self.dsn)
        try:
            value: object = await connection.fetchval(query, *args)
            return value
        finally:
            await connection.close()

    async def delete_test_rows(self, table: str, column: str) -> None:
        """Delete rows created by this module from a table if it exists.

        Args:
            table: Table name; a trusted module constant, never user input.
            column: Key column holding `TEST_PREFIX`-prefixed values.
        """
        if await self.fetchval("SELECT to_regclass($1)::text", table) is None:
            return
        await self.execute(f"DELETE FROM {table} WHERE {column} LIKE $1", f"{TEST_PREFIX}%")


class GraphFactory:
    """Build small, uniquely named graphs for repository round trips."""

    @staticmethod
    def unique_id() -> str:
        """Return a graph id that no other test run will reuse.

        Returns:
            A `TEST_PREFIX`-prefixed random id.
        """
        return f"{TEST_PREFIX}graph-{uuid4().hex}"

    @staticmethod
    def build(graph_id: str, label: str = "") -> ProceduralGraph:
        """Build a minimal valid graph.

        Args:
            graph_id: Public graph id.
            label: Stored as `metadata["label"]` to tell versions apart.

        Returns:
            A two-node graph with one terminal node.
        """
        return ProceduralGraph(
            id=graph_id,
            metadata={"label": label},
            nodes={"start": Node(id="start"), "answer": Node(id="answer")},
            edges=[],
            terminal_ids={"answer"},
        )


class BreakerScenario:
    """Drive a breaker through its full state machine.

    `InMemoryCircuitBreaker`, `SQLiteCircuitBreaker` and
    `PostgresCircuitBreaker` implement the `CircuitBreaker` protocol, so one
    script checks all three. The breaker
    must use `failure_threshold=2` and `recovery_seconds=RECOVERY_SECONDS`.
    """

    @staticmethod
    async def exercise(breaker: CircuitBreaker) -> None:
        """Assert closed, open, half-open, re-open and close transitions.

        Args:
            breaker: A fresh breaker with threshold 2 and a short recovery.
        """
        assert await breaker.allow_request_async()
        assert await breaker.allow_request_async()

        await breaker.record_failure_async()
        assert await breaker.allow_request_async(), "below threshold stays closed"
        await breaker.record_failure_async()
        assert not await breaker.allow_request_async(), "threshold opens the circuit"

        await asyncio.sleep(RECOVERY_WAIT_SECONDS)
        assert await breaker.allow_request_async(), "recovery admits one probe"
        assert not await breaker.allow_request_async(), "only one probe at a time"

        await breaker.record_failure_async()
        assert not await breaker.allow_request_async(), "failed probe re-opens"

        await asyncio.sleep(RECOVERY_WAIT_SECONDS)
        assert await breaker.allow_request_async()
        await asyncio.sleep(RECOVERY_WAIT_SECONDS)
        assert await breaker.allow_request_async(), "an abandoned probe lease expires"

        await breaker.record_success_async()
        assert await breaker.allow_request_async(), "success closes the circuit"
        assert await breaker.allow_request_async()
        await breaker.record_failure_async()
        assert await breaker.allow_request_async(), "success reset the failure count"


@pytest.mark.postgres
@requires_postgres
class TestPostgresRepository:
    """Behaviour of `PostgresRepository` against a live server."""

    @pytest.fixture
    def admin(self) -> PostgresAdmin:
        return PostgresAdmin(POSTGRES_DSN)

    @pytest.fixture
    async def repo(self, admin: PostgresAdmin) -> AsyncIterator[PostgresRepository]:
        repository = PostgresRepository(dsn=POSTGRES_DSN, max_size=4)
        await repository.initialize()
        try:
            yield repository
        finally:
            await repository.close()
            await admin.delete_test_rows("methodos_graphs", "id")
            await admin.delete_test_rows("methodos_rate_limits", "key")

    def test_constructor_rejects_invalid_configuration(self) -> None:
        with pytest.raises(ValueError, match="dsn"):
            PostgresRepository(dsn="  ")
        with pytest.raises(ValueError, match="pool sizes"):
            PostgresRepository(dsn=POSTGRES_DSN, min_size=0)
        with pytest.raises(ValueError, match="pool sizes"):
            PostgresRepository(dsn=POSTGRES_DSN, min_size=3, max_size=2)

    async def test_initialize_and_close_are_idempotent(self, admin: PostgresAdmin) -> None:
        repository = PostgresRepository(dsn=POSTGRES_DSN)
        await repository.initialize()
        await repository.initialize()
        version = await admin.fetchval("SELECT max(version) FROM methodos_schema_meta")
        assert version == 1
        await repository.close()
        await repository.close()
        # A closed repository lazily reopens on the next operation.
        with pytest.raises(FileNotFoundError):
            await repository.load_graph(GraphFactory.unique_id())
        await repository.close()

    async def test_failed_schema_setup_closes_pool_so_initialize_retries(
        self, admin: PostgresAdmin
    ) -> None:
        driver = admin.driver()
        repository = PostgresRepository(dsn=admin.read_only_dsn())
        with pytest.raises(driver.exceptions.ReadOnlySQLTransactionError):
            await repository.initialize()
        # Had the failed pool been kept, this call would return early instead.
        with pytest.raises(driver.exceptions.ReadOnlySQLTransactionError):
            await repository.initialize()
        await repository.close()

    async def test_rate_limit_validates_arguments(self, repo: PostgresRepository) -> None:
        with pytest.raises(ValueError, match="key"):
            await repo.consume_rate_limit("", 1)
        with pytest.raises(ValueError, match="limit"):
            await repo.consume_rate_limit(f"{TEST_PREFIX}rate", 0)

    async def test_rate_limit_allows_up_to_limit_then_resets_after_window(
        self, repo: PostgresRepository, admin: PostgresAdmin
    ) -> None:
        key = f"{TEST_PREFIX}rate-{uuid4().hex}"
        other_key = f"{TEST_PREFIX}rate-{uuid4().hex}"
        assert (await repo.consume_rate_limit(key, 2))[0]
        assert (await repo.consume_rate_limit(key, 2))[0]
        allowed, retry_after = await repo.consume_rate_limit(key, 2)
        assert not allowed
        assert 1 <= retry_after <= 60
        assert (await repo.consume_rate_limit(other_key, 2))[0], "keys are independent"

        await admin.execute(
            "UPDATE methodos_rate_limits SET window_started = window_started - 61 WHERE key = $1",
            key,
        )
        allowed, retry_after = await repo.consume_rate_limit(key, 2)
        assert allowed, "an expired window starts a fresh count"
        assert retry_after >= 59
        count = await admin.fetchval(
            "SELECT request_count FROM methodos_rate_limits WHERE key = $1", key
        )
        assert count == 1

    async def test_new_rate_limit_bucket_expires_ended_windows(
        self, repo: PostgresRepository, admin: PostgresAdmin
    ) -> None:
        stale = f"{TEST_PREFIX}rate-{uuid4().hex}"
        fresh = f"{TEST_PREFIX}rate-{uuid4().hex}"
        await repo.consume_rate_limit(stale, 1)
        await admin.execute(
            "UPDATE methodos_rate_limits SET window_started = window_started - 61 WHERE key = $1",
            stale,
        )
        await repo.consume_rate_limit(fresh, 1)
        remaining = await admin.fetchval(
            "SELECT count(*) FROM methodos_rate_limits WHERE key = ANY($1::text[])",
            [stale, fresh],
        )
        assert remaining == 1

    async def test_rate_limit_is_atomic_under_concurrency(self, repo: PostgresRepository) -> None:
        key = f"{TEST_PREFIX}rate-{uuid4().hex}"
        results = await asyncio.gather(*(repo.consume_rate_limit(key, 3) for _ in range(10)))
        assert sum(1 for allowed, _ in results if allowed) == 3

    async def test_load_missing_graph_raises(self, repo: PostgresRepository) -> None:
        with pytest.raises(FileNotFoundError, match="not found"):
            await repo.load_graph(GraphFactory.unique_id())

    async def test_save_graph_upserts_and_increments_revision(
        self, repo: PostgresRepository
    ) -> None:
        graph = GraphFactory.build(GraphFactory.unique_id(), "first")
        await repo.save_graph(graph)
        assert graph.revision == 0
        assert (await repo.load_graph(graph.id)).metadata["label"] == "first"

        second = GraphFactory.build(graph.id, "second")
        await repo.save_graph(second)
        assert second.revision == 1
        loaded = await repo.load_graph(graph.id)
        assert loaded.revision == 1
        assert loaded.metadata["label"] == "second"

    async def test_create_graph_never_replaces_existing(self, repo: PostgresRepository) -> None:
        graph = GraphFactory.build(GraphFactory.unique_id(), "original")
        await repo.create_graph(graph)
        with pytest.raises(GraphAlreadyExistsError):
            await repo.create_graph(GraphFactory.build(graph.id, "replacement"))
        assert (await repo.load_graph(graph.id)).metadata["label"] == "original"

    async def test_create_graph_propagates_other_database_errors(
        self, repo: PostgresRepository
    ) -> None:
        driver = PostgresAdmin.driver()
        graph = GraphFactory.build(f"{TEST_PREFIX}nul-\x00-byte")
        with pytest.raises(driver.exceptions.CharacterNotInRepertoireError):
            await repo.create_graph(graph)

    async def test_compare_and_swap_detects_missing_and_stale_revisions(
        self, repo: PostgresRepository
    ) -> None:
        graph = GraphFactory.build(GraphFactory.unique_id(), "v0")
        with pytest.raises(FileNotFoundError):
            await repo.save_graph_if_revision(graph, expected_revision=0)

        await repo.create_graph(graph)
        stored = await repo.save_graph_if_revision(
            GraphFactory.build(graph.id, "v1"), expected_revision=0
        )
        assert stored.revision == 1
        with pytest.raises(GraphRevisionConflictError, match="from 0 to 1"):
            await repo.save_graph_if_revision(
                GraphFactory.build(graph.id, "stale"), expected_revision=0
            )
        loaded = await repo.load_graph(graph.id)
        assert (loaded.revision, loaded.metadata["label"]) == (1, "v1")

    async def test_concurrent_compare_and_swap_admits_one_writer(
        self, repo: PostgresRepository
    ) -> None:
        graph_id = GraphFactory.unique_id()
        await repo.create_graph(GraphFactory.build(graph_id))
        results = await asyncio.gather(
            *(
                repo.save_graph_if_revision(
                    GraphFactory.build(graph_id, f"writer-{index}"), expected_revision=0
                )
                for index in range(4)
            ),
            return_exceptions=True,
        )
        winners = [result for result in results if isinstance(result, ProceduralGraph)]
        conflicts = [r for r in results if isinstance(r, GraphRevisionConflictError)]
        assert len(winners) == 1
        assert len(conflicts) == 3
        assert (await repo.load_graph(graph_id)).metadata["label"] == winners[0].metadata["label"]

    async def test_snapshot_guards_missing_graph_tag_and_revision(
        self, repo: PostgresRepository
    ) -> None:
        graph = GraphFactory.build(GraphFactory.unique_id())
        with pytest.raises(FileNotFoundError):
            await repo.snapshot(graph.id, "release")
        await repo.create_graph(graph)
        with pytest.raises(ValueError, match="invalid tag"):
            await repo.snapshot(graph.id, "../escape")
        with pytest.raises(GraphRevisionConflictError):
            await repo.snapshot_if_revision(graph.id, "release", expected_revision=5)
        await repo.snapshot_if_revision(graph.id, "release", expected_revision=0)

    async def test_snapshot_restore_round_trip(self, repo: PostgresRepository) -> None:
        graph_id = GraphFactory.unique_id()
        await repo.create_graph(GraphFactory.build(graph_id, "golden"))
        await repo.snapshot(graph_id, "golden")
        await repo.save_graph_if_revision(GraphFactory.build(graph_id, "broken"), 0)
        # Re-tagging overwrites the earlier snapshot body.
        await repo.snapshot(graph_id, "latest")
        await repo.save_graph_if_revision(GraphFactory.build(graph_id, "worse"), 1)
        await repo.snapshot(graph_id, "latest")

        restored = await repo.restore_snapshot(graph_id, "golden", expected_revision=2)
        assert (restored.id, restored.revision) == (graph_id, 3)
        assert restored.metadata["label"] == "golden"
        loaded = await repo.load_graph(graph_id)
        assert (loaded.revision, loaded.metadata["label"]) == (3, "golden")

        latest = await repo.restore_snapshot(graph_id, "latest")
        assert (latest.revision, latest.metadata["label"]) == (4, "worse")

    async def test_restore_rejects_missing_graph_snapshot_tag_and_stale_revision(
        self, repo: PostgresRepository
    ) -> None:
        graph_id = GraphFactory.unique_id()
        with pytest.raises(FileNotFoundError, match="graph"):
            await repo.restore_snapshot(graph_id, "golden")
        await repo.create_graph(GraphFactory.build(graph_id))
        with pytest.raises(ValueError, match="invalid tag"):
            await repo.restore_snapshot(graph_id, "bad tag")
        with pytest.raises(FileNotFoundError, match="snapshot"):
            await repo.restore_snapshot(graph_id, "golden")
        await repo.snapshot(graph_id, "golden")
        with pytest.raises(GraphRevisionConflictError):
            await repo.restore_snapshot(graph_id, "golden", expected_revision=9)
        assert (await repo.load_graph(graph_id)).revision == 0

    async def test_trajectories_round_trip_per_split_in_order(
        self, repo: PostgresRepository
    ) -> None:
        graph_id = GraphFactory.unique_id()
        await repo.create_graph(GraphFactory.build(graph_id))
        for index in range(3):
            await repo.append_trajectory(
                graph_id,
                "train",
                Trajectory(
                    task=Task(query=f"q{index}"),
                    steps=(("start", "go"), ("answer", f"a{index}")),
                    score=index / 2,
                ),
            )
        await repo.append_trajectory(
            graph_id, "val", Trajectory(task=Task(query="held-out"), steps=(), score=0.0)
        )

        train = [item async for item in repo.read_trajectories(graph_id, "train")]
        assert [item.task.query for item in train] == ["q0", "q1", "q2"]
        assert train[2].steps == (("start", "go"), ("answer", "a2"))
        assert train[2].score == 1.0
        val = [item async for item in repo.read_trajectories(graph_id, "val")]
        assert [item.task.query for item in val] == ["held-out"]
        empty = [item async for item in repo.read_trajectories(graph_id, "test")]
        assert empty == []

    async def test_trajectories_validate_split_and_graph_foreign_key(
        self, repo: PostgresRepository
    ) -> None:
        driver = PostgresAdmin.driver()
        trajectory = Trajectory(task=Task(query="q"), steps=(), score=0.0)
        with pytest.raises(ValueError, match="invalid split"):
            await repo.append_trajectory(GraphFactory.unique_id(), "../x", trajectory)
        with pytest.raises(ValueError, match="invalid split"):
            [item async for item in repo.read_trajectories(GraphFactory.unique_id(), "../x")]
        with pytest.raises(driver.exceptions.ForeignKeyViolationError):
            await repo.append_trajectory(GraphFactory.unique_id(), "train", trajectory)

    async def test_evolution_events_round_trip_oldest_first(self, repo: PostgresRepository) -> None:
        graph_id = GraphFactory.unique_id()
        await repo.create_graph(GraphFactory.build(graph_id))
        events = [
            EvolutionEvent(
                graph_id=graph_id,
                round_index=0,
                outcome="accepted",
                current_score=0.5,
                candidate_score=0.75,
                edit_count=2,
                created_at=1000.0,
            ),
            EvolutionEvent(
                graph_id=graph_id,
                round_index=1,
                outcome="no_candidate",
                current_score=0.75,
                candidate_score=None,
                edit_count=0,
                created_at=1001.0,
            ),
        ]
        for event in events:
            await repo.append_evolution_event(event)
        assert [item async for item in repo.read_evolution_events(graph_id)] == events
        other = [item async for item in repo.read_evolution_events(GraphFactory.unique_id())]
        assert other == []


@pytest.mark.postgres
@requires_postgres
class TestPostgresEvolutionJobStore:
    """Behaviour of `PostgresEvolutionJobStore` against a live server.

    `claim_next`, `counts` and `recover_expired` act on the whole table, so
    every test starts and ends with an empty job table.
    """

    @pytest.fixture
    def admin(self) -> PostgresAdmin:
        return PostgresAdmin(POSTGRES_DSN)

    @pytest.fixture
    async def store(self, admin: PostgresAdmin) -> AsyncIterator[PostgresEvolutionJobStore]:
        job_store = PostgresEvolutionJobStore(dsn=POSTGRES_DSN, max_size=4)
        await job_store.initialize()
        await admin.execute("TRUNCATE methodos_evolution_jobs")
        try:
            yield job_store
        finally:
            await job_store.close()
            await admin.execute("TRUNCATE methodos_evolution_jobs")

    def test_constructor_rejects_invalid_configuration(self) -> None:
        with pytest.raises(ValueError, match="dsn"):
            PostgresEvolutionJobStore(dsn="")
        with pytest.raises(ValueError, match="pool sizes"):
            PostgresEvolutionJobStore(dsn=POSTGRES_DSN, min_size=2, max_size=1)

    async def test_initialize_and_close_are_idempotent(self) -> None:
        job_store = PostgresEvolutionJobStore(dsn=POSTGRES_DSN)
        await job_store.initialize()
        await job_store.initialize()
        await job_store.close()
        await job_store.close()
        assert await job_store.get(str(uuid4())) is None, "store reopens lazily"
        await job_store.close()

    async def test_failed_schema_setup_closes_pool_so_initialize_retries(
        self, admin: PostgresAdmin
    ) -> None:
        driver = admin.driver()
        job_store = PostgresEvolutionJobStore(dsn=admin.read_only_dsn())
        with pytest.raises(driver.exceptions.ReadOnlySQLTransactionError):
            await job_store.initialize()
        with pytest.raises(driver.exceptions.ReadOnlySQLTransactionError):
            await job_store.initialize()
        await job_store.close()

    async def test_create_or_get_validates_arguments(
        self, store: PostgresEvolutionJobStore
    ) -> None:
        with pytest.raises(ValueError, match="graph_id"):
            await store.create_or_get(graph_id="", k_rounds=1, idempotency_key=None)
        with pytest.raises(ValueError, match="k_rounds"):
            await store.create_or_get(graph_id="g", k_rounds=0, idempotency_key=None)
        with pytest.raises(ValueError, match="max_active_jobs must"):
            await store.create_or_get(
                graph_id="g", k_rounds=1, idempotency_key=None, max_active_jobs=0
            )
        with pytest.raises(ValueError, match="max_active_jobs_per_graph"):
            await store.create_or_get(
                graph_id="g", k_rounds=1, idempotency_key=None, max_active_jobs_per_graph=0
            )
        with pytest.raises(ValueError, match="job_id"):
            await store.get("")

    async def test_create_or_get_is_idempotent_and_detects_conflicts(
        self, store: PostgresEvolutionJobStore
    ) -> None:
        created = await store.create_or_get(graph_id="g", k_rounds=2, idempotency_key="key-1")
        assert (created.status, created.attempt_count, created.lease_token) == ("queued", 0, None)
        assert created.idempotency_key == "key-1"
        repeated = await store.create_or_get(graph_id="g", k_rounds=2, idempotency_key="key-1")
        assert repeated == created
        with pytest.raises(JobIdempotencyConflictError):
            await store.create_or_get(graph_id="g", k_rounds=3, idempotency_key="key-1")
        with pytest.raises(JobIdempotencyConflictError):
            await store.create_or_get(graph_id="other", k_rounds=2, idempotency_key="key-1")

        unkeyed_a = await store.create_or_get(graph_id="g", k_rounds=2, idempotency_key=None)
        unkeyed_b = await store.create_or_get(graph_id="g", k_rounds=2, idempotency_key=None)
        assert unkeyed_a.job_id != unkeyed_b.job_id
        assert await store.get(created.job_id) == created

    async def test_idempotency_keys_are_scoped_per_tenant(
        self, store: PostgresEvolutionJobStore
    ) -> None:
        tenant_a = await store.create_or_get(
            graph_id="g", k_rounds=1, idempotency_key="shared", tenant_id="a"
        )
        tenant_b = await store.create_or_get(
            graph_id="g", k_rounds=1, idempotency_key="shared", tenant_id="b"
        )
        assert tenant_a.job_id != tenant_b.job_id
        assert (tenant_a.idempotency_key, tenant_a.tenant_id) == ("a:shared", "a")
        again = await store.create_or_get(
            graph_id="g", k_rounds=1, idempotency_key="shared", tenant_id="a"
        )
        assert again == tenant_a

    async def test_concurrent_first_use_of_a_key_is_idempotent(
        self, store: PostgresEvolutionJobStore
    ) -> None:
        """Racing first uses of one key all receive the single stored job."""
        results = await asyncio.gather(
            *(
                store.create_or_get(graph_id="g", k_rounds=1, idempotency_key="race")
                for _ in range(12)
            )
        )
        assert len({result.job_id for result in results}) == 1
        assert (await store.counts()).queued == 1

    async def test_tenant_quota_counts_only_active_jobs(
        self, store: PostgresEvolutionJobStore
    ) -> None:
        first = await store.create_or_get(
            graph_id="g1", k_rounds=1, idempotency_key=None, tenant_id="t", max_active_jobs=2
        )
        await store.create_or_get(
            graph_id="g2", k_rounds=1, idempotency_key=None, tenant_id="t", max_active_jobs=2
        )
        with pytest.raises(JobQuotaExceededError, match="active evolution-job quota exceeded"):
            await store.create_or_get(
                graph_id="g3", k_rounds=1, idempotency_key=None, tenant_id="t", max_active_jobs=2
            )
        other_tenant = await store.create_or_get(
            graph_id="g3", k_rounds=1, idempotency_key=None, tenant_id="u", max_active_jobs=2
        )
        assert other_tenant.tenant_id == "u"

        await store.update(first.job_id, status="succeeded", detail="done")
        third = await store.create_or_get(
            graph_id="g3", k_rounds=1, idempotency_key=None, tenant_id="t", max_active_jobs=2
        )
        assert third.status == "queued"

    async def test_unscoped_quota_applies_to_jobs_without_tenant(
        self, store: PostgresEvolutionJobStore
    ) -> None:
        await store.create_or_get(graph_id="g", k_rounds=1, idempotency_key=None)
        with pytest.raises(JobQuotaExceededError):
            await store.create_or_get(
                graph_id="h", k_rounds=1, idempotency_key=None, max_active_jobs=1
            )

    async def test_per_graph_quota(self, store: PostgresEvolutionJobStore) -> None:
        await store.create_or_get(
            graph_id="g", k_rounds=1, idempotency_key=None, max_active_jobs_per_graph=1
        )
        with pytest.raises(JobQuotaExceededError, match="for graph"):
            await store.create_or_get(
                graph_id="g", k_rounds=1, idempotency_key=None, max_active_jobs_per_graph=1
            )
        other = await store.create_or_get(
            graph_id="h",
            k_rounds=1,
            idempotency_key=None,
            max_active_jobs=5,
            max_active_jobs_per_graph=1,
        )
        assert other.graph_id == "h"

    async def test_quota_is_atomic_under_concurrency(
        self, store: PostgresEvolutionJobStore
    ) -> None:
        results = await asyncio.gather(
            *(
                store.create_or_get(
                    graph_id="g",
                    k_rounds=1,
                    idempotency_key=None,
                    tenant_id="quota-tenant",
                    max_active_jobs=1,
                )
                for _ in range(8)
            ),
            return_exceptions=True,
        )
        assert sum(1 for r in results if isinstance(r, EvolutionJob)) == 1
        assert sum(1 for r in results if isinstance(r, JobQuotaExceededError)) == 7

    async def test_claim_next_takes_oldest_queued_job_with_a_lease(
        self, store: PostgresEvolutionJobStore
    ) -> None:
        with pytest.raises(ValueError, match="lease_seconds"):
            await store.claim_next(lease_seconds=0)
        assert await store.claim_next() is None

        first = await store.create_or_get(graph_id="g1", k_rounds=1, idempotency_key=None)
        second = await store.create_or_get(graph_id="g2", k_rounds=1, idempotency_key=None)
        claimed = await store.claim_next(lease_seconds=60)
        assert claimed is not None
        assert claimed.job_id == first.job_id
        assert claimed.status == "running"
        assert claimed.attempt_count == 1
        assert claimed.lease_token
        assert claimed.lease_expires_at is not None
        assert claimed.lease_expires_at > claimed.updated_at + 50

        next_claim = await store.claim_next()
        assert next_claim is not None
        assert next_claim.job_id == second.job_id
        assert next_claim.lease_token != claimed.lease_token
        assert await store.claim_next() is None
        assert await store.counts() == EvolutionJobCounts(queued=0, running=2, failed=0)

    async def test_concurrent_workers_never_claim_the_same_job(
        self, store: PostgresEvolutionJobStore
    ) -> None:
        for index in range(3):
            await store.create_or_get(graph_id=f"g{index}", k_rounds=1, idempotency_key=None)
        claims = await asyncio.gather(*(store.claim_next() for _ in range(6)))
        claimed_ids = [job.job_id for job in claims if job is not None]
        assert len(claimed_ids) == 3
        assert len(set(claimed_ids)) == 3

    async def test_update_requires_current_lease_owner(
        self, store: PostgresEvolutionJobStore
    ) -> None:
        with pytest.raises(ValueError, match="unsupported"):
            await store.update("missing", status="paused")
        with pytest.raises(JobNotFoundError):
            await store.update("missing", status="failed")

        await store.create_or_get(graph_id="g", k_rounds=1, idempotency_key=None)
        claimed = await store.claim_next()
        assert claimed is not None and claimed.lease_token is not None
        with pytest.raises(JobLeaseLostError):
            await store.update(claimed.job_id, status="succeeded", lease_token="not-the-owner")

        done = await store.update(
            claimed.job_id, status="succeeded", detail="ok", lease_token=claimed.lease_token
        )
        assert (done.status, done.detail, done.lease_token, done.lease_expires_at) == (
            "succeeded",
            "ok",
            None,
            None,
        )
        with pytest.raises(JobLeaseLostError):
            await store.update(claimed.job_id, status="failed", lease_token=claimed.lease_token)
        assert await store.get(claimed.job_id) == done

    async def test_renew_lease_extends_only_live_owned_leases(
        self, store: PostgresEvolutionJobStore
    ) -> None:
        with pytest.raises(ValueError, match="lease_token"):
            await store.renew_lease("job", "", lease_seconds=1)
        with pytest.raises(ValueError, match="lease_seconds"):
            await store.renew_lease("job", "token", lease_seconds=0)

        await store.create_or_get(graph_id="g", k_rounds=1, idempotency_key=None)
        claimed = await store.claim_next(lease_seconds=5)
        assert claimed is not None and claimed.lease_token is not None
        assert claimed.lease_expires_at is not None
        renewed = await store.renew_lease(claimed.job_id, claimed.lease_token, lease_seconds=120)
        assert renewed.lease_expires_at is not None
        assert renewed.lease_expires_at > claimed.lease_expires_at
        assert renewed.lease_token == claimed.lease_token
        with pytest.raises(JobLeaseLostError):
            await store.renew_lease(claimed.job_id, "stolen", lease_seconds=120)

        expiring = await store.create_or_get(graph_id="h", k_rounds=1, idempotency_key=None)
        short = await store.claim_next(lease_seconds=0.05)
        assert short is not None and short.job_id == expiring.job_id
        assert short.lease_token is not None
        await asyncio.sleep(0.1)
        with pytest.raises(JobLeaseLostError):
            await store.renew_lease(short.job_id, short.lease_token, lease_seconds=60)

    async def test_recover_expired_requeues_then_fails_at_attempt_limit(
        self, store: PostgresEvolutionJobStore
    ) -> None:
        with pytest.raises(ValueError, match="max_attempts"):
            await store.recover_expired(max_attempts=0)

        job = await store.create_or_get(graph_id="g", k_rounds=1, idempotency_key=None)
        await store.create_or_get(graph_id="live", k_rounds=1, idempotency_key=None)
        first = await store.claim_next(lease_seconds=0.05)
        live = await store.claim_next(lease_seconds=60)
        assert first is not None and first.job_id == job.job_id
        assert live is not None
        await asyncio.sleep(0.1)

        assert await store.recover_expired(max_attempts=2) == 1
        requeued = await store.get(job.job_id)
        assert requeued is not None
        assert (requeued.status, requeued.lease_token, requeued.lease_expires_at) == (
            "queued",
            None,
            None,
        )
        assert requeued.detail == "worker lease expired; retrying"
        assert await store.counts() == EvolutionJobCounts(queued=1, running=1, failed=0)
        assert first.lease_token is not None
        with pytest.raises(JobLeaseLostError):
            await store.update(job.job_id, status="succeeded", lease_token=first.lease_token)

        second = await store.claim_next(lease_seconds=0.05)
        assert second is not None
        assert (second.job_id, second.attempt_count) == (job.job_id, 2)
        await asyncio.sleep(0.1)
        assert await store.recover_expired(max_attempts=2) == 1
        failed = await store.get(job.job_id)
        assert failed is not None
        assert failed.status == "failed"
        assert failed.detail == "worker lease expired; retry limit reached"
        assert await store.counts() == EvolutionJobCounts(queued=0, running=1, failed=1)
        assert await store.recover_expired(max_attempts=2) == 0


@pytest.mark.postgres
@requires_postgres
class TestPostgresTokenBudget:
    """Behaviour of `PostgresTokenBudget` against a live server."""

    @pytest.fixture
    def admin(self) -> PostgresAdmin:
        return PostgresAdmin(POSTGRES_DSN)

    @pytest.fixture
    async def key(self, admin: PostgresAdmin) -> AsyncIterator[str]:
        yield f"{TEST_PREFIX}budget-{uuid4().hex}"
        await admin.delete_test_rows("methodos_token_budgets", "key")

    def test_constructor_rejects_invalid_configuration(self) -> None:
        with pytest.raises(ValueError, match="dsn"):
            PostgresTokenBudget(dsn=" ", key="k", max_total_tokens=1, max_input_tokens=1)
        with pytest.raises(ValueError, match="key"):
            PostgresTokenBudget(dsn=POSTGRES_DSN, key="", max_total_tokens=1, max_input_tokens=1)
        with pytest.raises(ValueError, match="max_total_tokens"):
            PostgresTokenBudget(dsn=POSTGRES_DSN, key="k", max_total_tokens=0, max_input_tokens=1)
        with pytest.raises(ValueError, match="max_input_tokens"):
            PostgresTokenBudget(dsn=POSTGRES_DSN, key="k", max_total_tokens=1, max_input_tokens=0)
        with pytest.raises(ValueError, match="pool sizes"):
            PostgresTokenBudget(
                dsn=POSTGRES_DSN, key="k", max_total_tokens=1, max_input_tokens=1, min_size=0
            )

    async def test_reserve_within_then_over_budget(self, key: str, admin: PostgresAdmin) -> None:
        budget = PostgresTokenBudget(
            dsn=POSTGRES_DSN, key=key, max_total_tokens=100, max_input_tokens=50
        )
        try:
            # "abcd" is one estimated token per message, so input is 2 tokens.
            assert await budget.reserve_async(system="abcd", user="abcd", output_tokens=40) == 2
            assert budget.consumed_tokens == 42
            assert await budget.reserve_async(system="abcd", user="abcd", output_tokens=56) == 2
            assert budget.consumed_tokens == 100
            with pytest.raises(BudgetExceededError, match="cumulative token budget"):
                await budget.reserve_async(system="abcd", user="abcd", output_tokens=1)
            assert budget.consumed_tokens == 100
            stored = await admin.fetchval(
                "SELECT consumed_tokens FROM methodos_token_budgets WHERE key = $1", key
            )
            assert stored == 100
        finally:
            await budget.close()
            await budget.close()

    async def test_reserve_validates_before_touching_the_database(self, key: str) -> None:
        budget = PostgresTokenBudget(
            dsn=POSTGRES_DSN, key=key, max_total_tokens=100, max_input_tokens=2
        )
        try:
            with pytest.raises(BudgetExceededError, match="input budget"):
                await budget.reserve_async(system="a" * 8, user="a" * 8, output_tokens=1)
            with pytest.raises(ValueError, match="output_tokens"):
                await budget.reserve_async(system="", user="", output_tokens=0)
            assert budget.consumed_tokens == 0
        finally:
            await budget.close()

    async def test_same_key_is_shared_and_other_keys_are_isolated(self, key: str) -> None:
        # Each empty message still counts as one estimated input token.
        worker_a = PostgresTokenBudget(
            dsn=POSTGRES_DSN, key=key, max_total_tokens=20, max_input_tokens=10
        )
        worker_b = PostgresTokenBudget(
            dsn=POSTGRES_DSN, key=key, max_total_tokens=20, max_input_tokens=10
        )
        other = PostgresTokenBudget(
            dsn=POSTGRES_DSN, key=f"{key}-other", max_total_tokens=20, max_input_tokens=10
        )
        try:
            await worker_a.reserve_async(system="", user="", output_tokens=8)
            assert worker_a.consumed_tokens == 10
            with pytest.raises(BudgetExceededError):
                await worker_b.reserve_async(system="", user="", output_tokens=9)
            await worker_b.reserve_async(system="", user="", output_tokens=8)
            assert worker_b.consumed_tokens == 20, "worker B sees worker A's spend"
            await other.reserve_async(system="", user="", output_tokens=18)
            assert other.consumed_tokens == 20
        finally:
            await worker_a.close()
            await worker_b.close()
            await other.close()

    async def test_concurrent_reservations_never_overspend(self, key: str) -> None:
        budget = PostgresTokenBudget(
            dsn=POSTGRES_DSN, key=key, max_total_tokens=30, max_input_tokens=10, max_size=5
        )
        try:
            # Every request costs 2 estimated input tokens + 1 output token.
            await budget.reserve_async(system="", user="", output_tokens=1)
            results = await asyncio.gather(
                *(budget.reserve_async(system="", user="", output_tokens=1) for _ in range(20)),
                return_exceptions=True,
            )
            assert sum(1 for result in results if result == 2) == 9
            assert sum(1 for r in results if isinstance(r, BudgetExceededError)) == 11
        finally:
            await budget.close()

    async def test_cost_ceiling_is_enforced(self, key: str) -> None:
        pricing = TokenPricing(
            max_total_cost_usd=0.025, input_cost_per_1k_usd=0.0, output_cost_per_1k_usd=1.0
        )
        budget = PostgresTokenBudget(
            dsn=POSTGRES_DSN,
            key=key,
            max_total_tokens=1_000,
            max_input_tokens=10,
            pricing=pricing,
        )
        try:
            await budget.reserve_async(system="", user="", output_tokens=10)
            await budget.reserve_async(system="", user="", output_tokens=10)
            assert budget.consumed_cost_usd == pytest.approx(0.02)
            with pytest.raises(BudgetExceededError):
                await budget.reserve_async(system="", user="", output_tokens=10)
            assert budget.consumed_tokens == 24
        finally:
            await budget.close()

    @pytest.mark.parametrize(("max_total_tokens", "output_tokens"), [(10, 500), (10_000, 500)])
    async def test_first_reservation_respects_token_and_cost_ceilings(
        self, key: str, max_total_tokens: int, output_tokens: int
    ) -> None:
        """A new key's first reservation is checked like every later one."""
        pricing = TokenPricing(
            max_total_cost_usd=0.001, input_cost_per_1k_usd=0.0, output_cost_per_1k_usd=1.0
        )
        budget = PostgresTokenBudget(
            dsn=POSTGRES_DSN,
            key=key,
            max_total_tokens=max_total_tokens,
            max_input_tokens=10,
            pricing=pricing,
        )
        try:
            with pytest.raises(BudgetExceededError):
                await budget.reserve_async(system="", user="", output_tokens=output_tokens)
            assert budget.consumed_tokens == 0
            assert budget.consumed_cost_usd == 0.0
        finally:
            await budget.close()

    async def test_borrowed_pool_is_shared_and_left_open_for_its_owner(self, key: str) -> None:
        pool = PostgresTokenBudget.shared_pool(dsn=POSTGRES_DSN)
        first = PostgresTokenBudget(pool=pool, key=key, max_total_tokens=20, max_input_tokens=10)
        second = PostgresTokenBudget(
            pool=pool, key=f"{key}-other", max_total_tokens=20, max_input_tokens=10
        )
        try:
            await first.reserve_async(system="", user="", output_tokens=8)
            opened = pool.pool
            await second.reserve_async(system="", user="", output_tokens=8)
            assert opened is not None
            assert pool.pool is opened, "both budgets use one asyncpg pool"
            await first.close()
            assert pool.pool is opened, "a borrower does not close the shared pool"
            await second.reserve_async(system="", user="", output_tokens=8)
            assert second.consumed_tokens == 20
        finally:
            await pool.close()
        assert pool.pool is None

    async def test_failed_table_setup_closes_pool_so_next_call_retries(
        self, key: str, admin: PostgresAdmin
    ) -> None:
        driver = admin.driver()
        budget = PostgresTokenBudget(
            dsn=admin.read_only_dsn(), key=key, max_total_tokens=10, max_input_tokens=10
        )
        for _ in range(2):
            with pytest.raises(driver.exceptions.ReadOnlySQLTransactionError):
                await budget.reserve_async(system="", user="", output_tokens=1)
        await budget.close()


@pytest.mark.postgres
@requires_postgres
class TestPostgresCircuitBreaker:
    """Behaviour of `PostgresCircuitBreaker` against a live server."""

    @pytest.fixture
    def admin(self) -> PostgresAdmin:
        return PostgresAdmin(POSTGRES_DSN)

    @pytest.fixture
    async def key(self, admin: PostgresAdmin) -> AsyncIterator[str]:
        yield f"{TEST_PREFIX}breaker-{uuid4().hex}"
        await admin.delete_test_rows("methodos_circuit_breakers", "key")

    def test_constructor_rejects_invalid_configuration(self) -> None:
        with pytest.raises(ValueError, match="dsn"):
            PostgresCircuitBreaker(dsn="", key="k")
        with pytest.raises(ValueError, match="key"):
            PostgresCircuitBreaker(dsn=POSTGRES_DSN, key="")
        with pytest.raises(ValueError, match="failure_threshold"):
            PostgresCircuitBreaker(dsn=POSTGRES_DSN, key="k", failure_threshold=0)
        with pytest.raises(ValueError, match="recovery_seconds"):
            PostgresCircuitBreaker(dsn=POSTGRES_DSN, key="k", recovery_seconds=0)
        with pytest.raises(ValueError, match="pool sizes"):
            PostgresCircuitBreaker(dsn=POSTGRES_DSN, key="k", min_size=2, max_size=1)

    async def test_full_state_machine(self, key: str) -> None:
        breaker = PostgresCircuitBreaker(
            dsn=POSTGRES_DSN, key=key, failure_threshold=2, recovery_seconds=RECOVERY_SECONDS
        )
        try:
            await BreakerScenario.exercise(breaker)
        finally:
            await breaker.close()
            await breaker.close()

    async def test_state_is_shared_between_workers_with_the_same_key(self, key: str) -> None:
        worker_a = PostgresCircuitBreaker(dsn=POSTGRES_DSN, key=key, failure_threshold=1)
        worker_b = PostgresCircuitBreaker(dsn=POSTGRES_DSN, key=key, failure_threshold=1)
        isolated = PostgresCircuitBreaker(dsn=POSTGRES_DSN, key=f"{key}-x", failure_threshold=1)
        try:
            # A failure on a key with no row yet opens it at threshold 1.
            await worker_a.record_failure_async()
            assert not await worker_b.allow_request_async()
            assert await isolated.allow_request_async()
            await worker_b.record_success_async()
            assert await worker_a.allow_request_async()
        finally:
            await worker_a.close()
            await worker_b.close()
            await isolated.close()

    async def test_success_on_unknown_key_creates_closed_state(
        self, key: str, admin: PostgresAdmin
    ) -> None:
        breaker = PostgresCircuitBreaker(dsn=POSTGRES_DSN, key=key)
        try:
            await breaker.record_success_async()
            assert await breaker.allow_request_async()
            failures = await admin.fetchval(
                "SELECT failure_count FROM methodos_circuit_breakers WHERE key = $1", key
            )
            assert failures == 0
        finally:
            await breaker.close()

    async def test_concurrent_half_open_admits_a_single_probe(self, key: str) -> None:
        breaker = PostgresCircuitBreaker(
            dsn=POSTGRES_DSN,
            key=key,
            failure_threshold=1,
            recovery_seconds=RECOVERY_SECONDS,
            max_size=5,
        )
        try:
            await breaker.record_failure_async()
            await asyncio.sleep(RECOVERY_WAIT_SECONDS)
            results = await asyncio.gather(*(breaker.allow_request_async() for _ in range(8)))
            assert results.count(True) == 1
        finally:
            await breaker.close()

    async def test_failed_table_setup_closes_pool_so_next_call_retries(
        self, key: str, admin: PostgresAdmin
    ) -> None:
        driver = admin.driver()
        breaker = PostgresCircuitBreaker(dsn=admin.read_only_dsn(), key=key)
        for _ in range(2):
            with pytest.raises(driver.exceptions.ReadOnlySQLTransactionError):
                await breaker.allow_request_async()
        await breaker.close()


class TestInMemoryCircuitBreaker:
    """`InMemoryCircuitBreaker` follows the same transitions as the durable ones."""

    async def test_full_state_machine(self) -> None:
        breaker = InMemoryCircuitBreaker(failure_threshold=2, recovery_seconds=RECOVERY_SECONDS)
        await BreakerScenario.exercise(breaker)

    async def test_concurrent_half_open_admits_a_single_probe(self) -> None:
        breaker = InMemoryCircuitBreaker(failure_threshold=1, recovery_seconds=RECOVERY_SECONDS)
        await breaker.record_failure_async()
        await asyncio.sleep(RECOVERY_WAIT_SECONDS)
        results = await asyncio.gather(*(breaker.allow_request_async() for _ in range(8)))
        assert results.count(True) == 1


class TestSQLiteCircuitBreaker:
    """Behaviour of `SQLiteCircuitBreaker`; runs without a Postgres server."""

    @pytest.fixture
    def database_path(self, tmp_path: Path) -> Path:
        return tmp_path / "nested" / "breakers.db"

    def test_constructor_rejects_invalid_configuration(self, database_path: Path) -> None:
        with pytest.raises(ValueError, match="key"):
            SQLiteCircuitBreaker(database_path=database_path, key="")
        with pytest.raises(ValueError, match="failure_threshold"):
            SQLiteCircuitBreaker(database_path=database_path, key="k", failure_threshold=0)
        with pytest.raises(ValueError, match="recovery_seconds"):
            SQLiteCircuitBreaker(database_path=database_path, key="k", recovery_seconds=0)

    async def test_full_state_machine(self, database_path: Path) -> None:
        breaker = SQLiteCircuitBreaker(
            database_path=database_path,
            key="provider",
            failure_threshold=2,
            recovery_seconds=RECOVERY_SECONDS,
        )
        assert database_path.exists()
        await BreakerScenario.exercise(breaker)

    async def test_state_is_shared_through_the_database_file(self, database_path: Path) -> None:
        worker_a = SQLiteCircuitBreaker(
            database_path=database_path, key="provider", failure_threshold=1
        )
        worker_b = SQLiteCircuitBreaker(
            database_path=database_path, key="provider", failure_threshold=1
        )
        isolated = SQLiteCircuitBreaker(
            database_path=database_path, key="other", failure_threshold=1
        )
        await worker_a.record_failure_async()
        assert not await worker_b.allow_request_async()
        assert await isolated.allow_request_async()
        await worker_b.record_success_async()
        assert await worker_a.allow_request_async()

    async def test_concurrent_half_open_admits_a_single_probe(self, database_path: Path) -> None:
        breaker = SQLiteCircuitBreaker(
            database_path=database_path,
            key="provider",
            failure_threshold=1,
            recovery_seconds=RECOVERY_SECONDS,
        )
        await breaker.record_failure_async()
        await asyncio.sleep(RECOVERY_WAIT_SECONDS)
        results = await asyncio.gather(*(breaker.allow_request_async() for _ in range(8)))
        assert results.count(True) == 1

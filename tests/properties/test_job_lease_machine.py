"""Hypothesis state machine for `SQLiteEvolutionJobStore` leases.

Random sequences of create, claim, renew, complete, fail, expire and
recover run against a store in a temporary directory and are compared with
a reference model after every step. Lease expiry is simulated by moving a
job's `lease_expires_at` into the past, so no step sleeps.

Invariants: a running job holds exactly one live token and no token leases
two jobs; attempts never exceed the recovery limit; terminal jobs never
change; an idempotency key maps to one job.
"""

from __future__ import annotations

import asyncio
import tempfile
import time
from collections.abc import Coroutine
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, TypeVar

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    Bundle,
    MultipleResults,
    RuleBasedStateMachine,
    invariant,
    multiple,
    rule,
)

from methodos.jobs import (
    EvolutionJobCounts,
    JobIdempotencyConflictError,
    JobLeaseLostError,
    SQLiteEvolutionJobStore,
)

ResultT = TypeVar("ResultT")

GRAPH_IDS = st.sampled_from(["g1", "g2"])
KEYS = st.sampled_from([None, "k1", "k2", "k3"])


@dataclass(slots=True)
class ModelJob:
    """Reference state of one job.

    Attributes:
        graph_id: Graph the job was created for.
        created_at: Creation time reported by the store.
        status: Expected status.
        attempts: Expected claim count.
        token: Live lease token while running.
        expired: Whether the live lease was moved into the past.
    """

    graph_id: str
    created_at: float
    status: str = "queued"
    attempts: int = 0
    token: str | None = None
    expired: bool = False


@settings(max_examples=40, stateful_step_count=25, deadline=None)
class JobLeaseMachine(RuleBasedStateMachine):
    """Drives one SQLite job store and mirrors it in `ModelJob` records."""

    MAX_ATTEMPTS: ClassVar[int] = 2
    TERMINAL: ClassVar[frozenset[str]] = frozenset({"succeeded", "failed"})

    jobs = Bundle("jobs")
    tokens = Bundle("tokens")

    def __init__(self) -> None:
        super().__init__()
        self.directory = tempfile.TemporaryDirectory()
        self.loop = asyncio.new_event_loop()
        self.store = SQLiteEvolutionJobStore(Path(self.directory.name) / "jobs.db")
        self.model: dict[str, ModelJob] = {}
        self.keys: dict[str, str] = {}
        self.token_owner: dict[str, str] = {}
        self.terminal_snapshots: dict[str, Any] = {}

    def teardown(self) -> None:
        self.loop.close()
        self.directory.cleanup()

    def run(self, coroutine: Coroutine[Any, Any, ResultT]) -> ResultT:
        """Run one store coroutine to completion on the machine's loop."""
        return self.loop.run_until_complete(coroutine)

    def oldest_queued(self) -> set[str]:
        """Return the queued job ids that share the oldest creation time."""
        queued = {job_id: job for job_id, job in self.model.items() if job.status == "queued"}
        if not queued:
            return set()
        oldest = min(job.created_at for job in queued.values())
        return {job_id for job_id, job in queued.items() if job.created_at == oldest}

    @rule(target=jobs, graph_id=GRAPH_IDS, key=KEYS)
    def create(self, graph_id: str, key: str | None) -> MultipleResults[str]:
        existing = self.keys.get(key) if key is not None else None
        if existing is not None and self.model[existing].graph_id != graph_id:
            with pytest.raises(JobIdempotencyConflictError):
                self.run(
                    self.store.create_or_get(graph_id=graph_id, k_rounds=1, idempotency_key=key)
                )
            return multiple()
        job = self.run(self.store.create_or_get(graph_id=graph_id, k_rounds=1, idempotency_key=key))
        if existing is not None:
            assert job.job_id == existing
            return multiple()
        assert job.job_id not in self.model
        assert (job.status, job.attempt_count, job.lease_token) == ("queued", 0, None)
        self.model[job.job_id] = ModelJob(graph_id=graph_id, created_at=job.created_at)
        if key is not None:
            self.keys[key] = job.job_id
        return multiple(job.job_id)

    @rule(target=tokens)
    def claim(self) -> MultipleResults[str]:
        candidates = self.oldest_queued()
        job = self.run(self.store.claim_next(lease_seconds=300.0))
        if not candidates:
            assert job is None
            return multiple()
        assert job is not None
        assert job.job_id in candidates
        assert job.lease_token is not None
        assert job.lease_token not in self.token_owner
        record = self.model[job.job_id]
        record.status, record.attempts, record.token, record.expired = (
            "running",
            record.attempts + 1,
            job.lease_token,
            False,
        )
        self.token_owner[job.lease_token] = job.job_id
        return multiple(job.lease_token)

    @rule(token=tokens)
    def renew(self, token: str) -> None:
        job_id = self.token_owner[token]
        record = self.model[job_id]
        if record.token == token and not record.expired:
            renewed = self.run(self.store.renew_lease(job_id, token, lease_seconds=300.0))
            assert renewed.lease_token == token
            return
        with pytest.raises(JobLeaseLostError):
            self.run(self.store.renew_lease(job_id, token, lease_seconds=300.0))

    @rule(token=tokens, status=st.sampled_from(["succeeded", "failed"]))
    def finish(self, token: str, status: str) -> None:
        job_id = self.token_owner[token]
        record = self.model[job_id]
        if record.token != token:
            with pytest.raises(JobLeaseLostError):
                self.run(self.store.update(job_id, status=status, lease_token=token))
            return
        job = self.run(self.store.update(job_id, status=status, lease_token=token))
        assert (job.status, job.lease_token, job.lease_expires_at) == (status, None, None)
        record.status, record.token = status, None
        self.terminal_snapshots[job_id] = job

    @rule(job_id=jobs)
    def expire(self, job_id: str) -> None:
        record = self.model[job_id]
        if record.status != "running":
            return
        with self.store.database.transaction() as connection:
            connection.execute(
                "UPDATE evolution_jobs SET lease_expires_at = ? WHERE job_id = ?",
                (time.time() - 1.0, job_id),
            )
        record.expired = True

    @rule()
    def recover(self) -> None:
        expired = [job for job in self.model.values() if job.status == "running" and job.expired]
        recovered = self.run(self.store.recover_expired(max_attempts=self.MAX_ATTEMPTS))
        assert recovered == len(expired)
        for job in expired:
            job.status = "failed" if job.attempts >= self.MAX_ATTEMPTS else "queued"
            job.token, job.expired = None, False

    @invariant()
    def matches_model(self) -> None:
        for job_id, record in self.model.items():
            job = self.run(self.store.get(job_id))
            assert job is not None
            assert (job.status, job.attempt_count, job.lease_token) == (
                record.status,
                record.attempts,
                record.token,
            )
            assert (job.lease_expires_at is not None) == (record.status == "running")

    @invariant()
    def leases_are_exclusive(self) -> None:
        live = [job.token for job in self.model.values() if job.token is not None]
        assert len(live) == len(set(live))
        assert all(
            (job.token is not None) == (job.status == "running") for job in self.model.values()
        )

    @invariant()
    def attempts_are_bounded(self) -> None:
        assert all(job.attempts <= self.MAX_ATTEMPTS for job in self.model.values())

    @invariant()
    def terminal_jobs_are_final(self) -> None:
        for job_id, snapshot in self.terminal_snapshots.items():
            assert self.run(self.store.get(job_id)) == snapshot

    @invariant()
    def keys_map_to_one_job(self) -> None:
        assert len(set(self.keys.values())) == len(self.keys)

    @invariant()
    def counts_match(self) -> None:
        statuses = [job.status for job in self.model.values()]
        assert self.run(self.store.counts()) == EvolutionJobCounts(
            queued=statuses.count("queued"),
            running=statuses.count("running"),
            failed=statuses.count("failed"),
        )


TestJobLeaseMachine = JobLeaseMachine.TestCase

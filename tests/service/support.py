"""Shared fixtures and test doubles for the service tests."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.types import Message, Receive, Scope

from methodos.domain.schema import Node, ProceduralGraph
from methodos.jobs import (
    EvolutionJob,
    EvolutionJobCounts,
    EvolutionJobStatus,
    JobIdempotencyConflictError,
    SQLiteEvolutionJobStore,
)
from methodos.service import ApiApplication
from methodos.storage import SQLiteRepository
from tests.conftest import ScriptedLLM


class ServiceTestCase:
    """Base class providing a seeded repository and a test client."""

    @pytest.fixture
    def graph(self) -> ProceduralGraph:
        """Standard sample graph for service tests."""
        return ProceduralGraph(
            id="g1",
            nodes={
                "start": Node(id="start"),
                "search": Node(id="search"),
                "answer": Node(id="answer"),
            },
            edges=[],
            terminal_ids={"answer"},
        )

    @pytest.fixture
    def seeded_repo(self, graph: ProceduralGraph, tmp_path: Path) -> SQLiteRepository:
        """SQLite repo with one pre-saved graph."""
        repo = SQLiteRepository(db_path=tmp_path / "test.db")
        asyncio.run(repo.save_graph(graph))
        return repo

    @pytest.fixture
    def client(self, seeded_repo: SQLiteRepository) -> Iterator[TestClient]:
        """FastAPI TestClient with a seeded SQLite repo and a ScriptedLLM."""
        scripted_llm = ScriptedLLM(responses=["guidance-text"])
        app = ApiApplication.from_env(repo=seeded_repo, llm=scripted_llm).build()
        with TestClient(app) as test_client:
            yield test_client


class AsgiExchange:
    """Drives one raw ASGI request through an app and records the response."""

    def __init__(self, *messages: Message) -> None:
        """Queue the request messages the app will receive."""
        self.receive = ScriptedReceive(*messages)
        self.send = RecordingSend()

    @staticmethod
    def post_scope(path: str) -> Scope:
        """Return the scope of a JSON `POST` to `path`."""
        return {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": [(b"host", b"test"), (b"content-type", b"application/json")],
            "client": ("test", 1234),
            "server": ("test", 80),
        }

    async def run(self, app: FastAPI, path: str, receive: Receive | None = None) -> None:
        """Send a `POST` to `path` within the app's lifespan."""
        async with app.router.lifespan_context(app):
            await app(self.post_scope(path), receive or self.receive, self.send)

    @property
    def status(self) -> int:
        """Return the response status."""
        start = next(
            message for message in self.send.messages if message["type"] == "http.response.start"
        )
        status: int = start["status"]
        return status

    @property
    def body(self) -> bytes:
        """Return the first response body chunk."""
        chunk = next(
            message for message in self.send.messages if message["type"] == "http.response.body"
        )
        body: bytes = chunk["body"]
        return body


class ScriptedReceive:
    """ASGI `receive` that returns queued messages in order."""

    def __init__(self, *messages: Message) -> None:
        self.messages = list(messages)

    async def __call__(self) -> Message:
        return self.messages.pop(0)


class SlowReceive:
    """ASGI `receive` that answers after a delay."""

    def __init__(self, delay: float) -> None:
        self.delay = delay

    async def __call__(self) -> Message:
        await asyncio.sleep(self.delay)
        return {"type": "http.request", "body": b"{}", "more_body": False}


class RecordingSend:
    """ASGI `send` that records every message."""

    def __init__(self) -> None:
        self.messages: list[Message] = []

    async def __call__(self, message: Message) -> None:
        self.messages.append(message)


class PartialRepository:
    """Partial repository that records the lifecycle calls the service makes."""

    def __init__(self) -> None:
        self.initialized = False
        self.closed = False

    async def initialize(self) -> None:
        self.initialized = True

    async def close(self) -> None:
        self.closed = True


class RepositoryWithProbe(PartialRepository):
    """Partial repository whose readiness probe finds a graph."""

    def __init__(self, graph: ProceduralGraph) -> None:
        super().__init__()
        self.graph = graph

    async def load_graph(self, graph_id: str) -> ProceduralGraph:
        del graph_id
        return self.graph


class BrokenRepository(PartialRepository):
    """Partial repository whose storage is unavailable."""

    async def load_graph(self, graph_id: str) -> ProceduralGraph:
        del graph_id
        raise RuntimeError("storage unavailable")


class HangingLLM:
    """LLM client that blocks until cancelled."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cancelled = asyncio.Event()

    async def complete(self, **kwargs: object) -> str:
        del kwargs
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        return "unreachable"

    async def close(self) -> None:
        """Release nothing; the client holds no resources."""


class NullExecutor:
    """Job executor that does nothing."""

    async def execute(self, job: EvolutionJob) -> None:
        del job


class StaticRunner:
    """Basic runner that always queues `job-1` and knows no job."""

    async def start(self, *, graph_id: str, k_rounds: int, request_id: str) -> str:
        del graph_id, k_rounds, request_id
        return "job-1"

    async def status(self, job_id: str) -> EvolutionJobStatus | None:
        del job_id
        return None


class QueuedStatusRunner(StaticRunner):
    """Basic runner that reports every job as queued."""

    async def status(self, job_id: str) -> EvolutionJobStatus | None:
        return EvolutionJobStatus(job_id=job_id, status="queued")


class CheckingRunner:
    """Basic runner that checks its arguments and knows `job-1`."""

    async def start(self, *, graph_id: str, k_rounds: int, request_id: str) -> str:
        assert graph_id == "g1"
        assert k_rounds == 5
        assert request_id
        return "job-1"

    async def status(self, job_id: str) -> EvolutionJobStatus | None:
        if job_id != "job-1":
            return None
        return EvolutionJobStatus(job_id=job_id, status="running", detail="working")


class ConflictingIdempotentRunner(StaticRunner):
    """Idempotent runner whose key was used for a different request."""

    async def start_idempotent(
        self,
        *,
        graph_id: str,
        k_rounds: int,
        request_id: str,
        idempotency_key: str,
    ) -> str:
        del graph_id, k_rounds, request_id, idempotency_key
        raise JobIdempotencyConflictError("idempotency key was used for a different request")


class DeduplicatingRunner(QueuedStatusRunner):
    """Idempotent runner that records keys and returns one job id."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def start(self, *, graph_id: str, k_rounds: int, request_id: str) -> str:
        del graph_id, k_rounds, request_id
        return "job-basic"

    async def start_idempotent(
        self,
        *,
        graph_id: str,
        k_rounds: int,
        request_id: str,
        idempotency_key: str,
    ) -> str:
        del graph_id, k_rounds, request_id
        self.calls.append(idempotency_key)
        return "job-deduplicated"


class FailingJobStore(SQLiteEvolutionJobStore):
    """Job store whose queue counts are unavailable."""

    async def counts(self) -> EvolutionJobCounts:
        raise RuntimeError("job store unavailable")


class ClosingLLM(ScriptedLLM):
    """Scripted LLM that records being closed."""

    def __init__(self) -> None:
        super().__init__()
        self.closed = False

    async def close(self) -> None:
        self.closed = True

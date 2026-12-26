"""Tests for `methodos.service.middleware`."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Iterator

import pytest
import structlog
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from starlette.types import Message, Receive, Scope, Send
from structlog.testing import capture_logs

from methodos.service import (
    ApiApplication,
    ApiKeyAuthenticator,
    ErrorResponder,
    ServiceSettings,
)
from methodos.service.middleware import (
    BufferedReceive,
    InMemoryRateLimiter,
    ObservedSend,
    RequestHardeningMiddleware,
    RequestRejectedError,
)
from methodos.storage import SQLiteRepository
from tests.conftest import ScriptedLLM
from tests.service.support import (
    AsgiExchange,
    RecordingSend,
    ScriptedReceive,
    ServiceTestCase,
    SlowReceive,
)
from tests.support.base import MethodosTestCase


class RecordingApp:
    """ASGI app that reports the scope type it was called with."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        del receive
        await send({"type": "app.called", "scope": scope["type"]})


class TricklingReceive:
    """ASGI `receive` that sends one byte per interval and never finishes."""

    def __init__(self, interval: float) -> None:
        self.interval = interval

    async def __call__(self) -> Message:
        await asyncio.sleep(self.interval)
        return {"type": "http.request", "body": b"x", "more_body": True}


class TestBufferedReceive:
    async def test_replays_body_once_then_delegates(self) -> None:
        receive = ScriptedReceive(
            {"type": "http.request", "body": b"ab", "more_body": True},
            {"type": "http.request", "body": b"cd", "more_body": False},
            {"type": "http.disconnect"},
        )
        buffered = await BufferedReceive.read(receive, max_bytes=4, timeout=1.0, total_timeout=5.0)
        assert await buffered() == {"type": "http.request", "body": b"abcd", "more_body": False}
        assert await buffered() == {"type": "http.disconnect"}

    async def test_ignores_non_bytes_chunks(self) -> None:
        receive = ScriptedReceive({"type": "http.request", "body": None, "more_body": False})
        buffered = await BufferedReceive.read(receive, max_bytes=4, timeout=1.0, total_timeout=5.0)
        assert buffered.body == b""

    async def test_rejects_oversized_body(self) -> None:
        receive = ScriptedReceive({"type": "http.request", "body": b"abcde", "more_body": False})
        with pytest.raises(RequestRejectedError) as raised:
            await BufferedReceive.read(receive, max_bytes=4, timeout=1.0, total_timeout=5.0)
        assert raised.value.status_code == 413
        assert raised.value.code == "request_too_large"

    async def test_rejects_body_trickled_past_total_deadline(self) -> None:
        receive = TricklingReceive(interval=0.02)
        started = asyncio.get_running_loop().time()
        with pytest.raises(RequestRejectedError) as raised:
            await BufferedReceive.read(receive, max_bytes=1024, timeout=0.5, total_timeout=0.2)
        assert raised.value.status_code == 408
        assert raised.value.code == "request_timeout"
        assert asyncio.get_running_loop().time() - started < 0.5

    async def test_rejects_disconnect(self) -> None:
        receive = ScriptedReceive({"type": "http.disconnect"})
        with pytest.raises(RequestRejectedError) as raised:
            await BufferedReceive.read(receive, max_bytes=4, timeout=1.0, total_timeout=5.0)
        assert raised.value.status_code == 499


class TestObservedSend:
    async def test_hardens_response_start_only(self) -> None:
        recorder = RecordingSend()
        observed = ObservedSend(
            recorder,
            method="GET",
            path="/x",
            request_id="request-1",
            started_at=0.0,
            log_completion=True,
        )
        await observed(
            {"type": "http.response.start", "status": 200, "headers": [(b"x-frame-options", b"x")]}
        )
        await observed({"type": "http.response.body", "body": b"ok"})
        start, body = recorder.messages
        headers = dict(start["headers"])
        assert headers[b"x-request-id"] == b"request-1"
        assert headers[b"x-frame-options"] == b"DENY"
        assert headers[b"cache-control"] == b"no-store"
        assert body == {"type": "http.response.body", "body": b"ok"}


class TestInMemoryRateLimiter:
    async def test_limits_each_key_per_window(self) -> None:
        limiter = InMemoryRateLimiter()
        assert await limiter.consume_rate_limit("a", 1) == (True, 60)
        assert await limiter.consume_rate_limit("a", 1) == (False, 60)
        assert await limiter.consume_rate_limit("b", 1) == (True, 60)

    async def test_expires_old_requests(self) -> None:
        limiter = InMemoryRateLimiter()
        limiter.windows["a"] = deque([-1000.0])
        assert await limiter.consume_rate_limit("a", 1) == (True, 60)
        assert len(limiter.windows["a"]) == 1

    async def test_sweeps_idle_buckets(self) -> None:
        limiter = InMemoryRateLimiter()
        limiter.windows = {f"idle-{index}": deque([-1000.0]) for index in range(100)}
        limiter.swept_at = -1000.0
        assert await limiter.consume_rate_limit("active", 1) == (True, 60)
        assert list(limiter.windows) == ["active"]


class RecordingRateLimiter:
    """Rate limiter that admits every request and records each bucket."""

    def __init__(self) -> None:
        self.buckets: list[str] = []

    async def consume_rate_limit(self, key: str, limit: int) -> tuple[bool, int]:
        del limit
        self.buckets.append(key)
        return True, 60


class TestRateLimitBuckets(ServiceTestCase):
    KEY = "tenant-key-0123456789abcdef"

    def test_unauthenticated_key_guessing_is_limited_per_client(
        self, seeded_repo: SQLiteRepository, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("METHODOS_TENANT_KEYS", f"acme:{self.KEY}")
        monkeypatch.setenv("METHODOS_RATE_LIMIT_PER_MINUTE", "2")
        app = ApiApplication.from_env(repo=seeded_repo, llm=ScriptedLLM()).build()
        with TestClient(app) as limited_client:
            statuses = [
                limited_client.get("/v1/graphs/g1", headers={"x-api-key": f"guess-{index}"})
                for index in range(6)
            ]
        assert [response.status_code for response in statuses] == [401, 401] + [429] * 4

    def test_authenticated_requests_also_consume_their_key_bucket(
        self, seeded_repo: SQLiteRepository
    ) -> None:
        limiter = RecordingRateLimiter()
        application = ApiApplication(
            repo=seeded_repo,
            llm=ScriptedLLM(),
            settings=ServiceSettings(api_keys=(self.KEY,), rate_limit_per_minute=5),
        )
        application.rate_limiter = limiter
        with TestClient(application.build()) as raw_client:
            raw_client.get("/v1/graphs/g1", headers={"x-api-key": self.KEY})
            raw_client.get("/v1/graphs/g1", headers={"x-api-key": "wrong"})
        client_bucket, key_bucket, failed_client_bucket = limiter.buckets
        assert client_bucket == failed_client_bucket
        assert key_bucket != client_bucket
        assert self.KEY not in key_bucket


class TestRequestHardening(ServiceTestCase):
    def test_response_has_request_id_and_security_headers(self, client: TestClient) -> None:
        response = client.get("/health", headers={"x-request-id": "request-1"})
        assert response.headers["x-request-id"] == "request-1"
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["x-frame-options"] == "DENY"
        assert response.headers["cache-control"] == "no-store"

    @pytest.mark.parametrize("request_id", ["bad request", "/unsafe", "x" * 129])
    def test_invalid_request_id_is_replaced(self, client: TestClient, request_id: str) -> None:
        response = client.get("/health", headers={"x-request-id": request_id})
        assert response.status_code == 200
        assert response.headers["x-request-id"] != request_id
        assert len(response.headers["x-request-id"]) == 36

    def test_rejects_oversized_declared_body(
        self,
        seeded_repo: SQLiteRepository,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("METHODOS_MAX_BODY_BYTES", "10")
        app = ApiApplication.from_env(repo=seeded_repo, llm=ScriptedLLM(responses=["x"])).build()
        with TestClient(app) as size_client:
            response = size_client.post(
                "/v1/graphs",
                headers={"content-length": "11"},
                json={"id": "g2"},
            )
        assert response.status_code == 413
        assert response.json()["code"] == "request_too_large"
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["x-frame-options"] == "DENY"
        assert response.headers["referrer-policy"] == "no-referrer"

    def test_rejects_invalid_declared_body_length(
        self,
        seeded_repo: SQLiteRepository,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("METHODOS_MAX_BODY_BYTES", "10")
        app = ApiApplication.from_env(repo=seeded_repo, llm=ScriptedLLM(responses=["x"])).build()
        with TestClient(app) as size_client:
            response = size_client.post(
                "/v1/graphs",
                headers={"content-length": "not-a-number"},
                json={"id": "g2"},
            )
        assert response.status_code == 413
        assert response.json()["code"] == "request_too_large"

    async def test_rejects_oversized_streamed_body(
        self,
        seeded_repo: SQLiteRepository,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("METHODOS_MAX_BODY_BYTES", "10")
        app = ApiApplication.from_env(repo=seeded_repo, llm=ScriptedLLM(responses=["x"])).build()
        exchange = AsgiExchange(
            {"type": "http.request", "body": b'{"id":', "more_body": True},
            {"type": "http.request", "body": b'"body-that-is-too-large"}', "more_body": False},
        )

        await exchange.run(app, "/v1/graphs")

        assert exchange.status == 413

    async def test_stops_processing_when_client_disconnects_during_upload(
        self,
        seeded_repo: SQLiteRepository,
    ) -> None:
        app = ApiApplication.from_env(repo=seeded_repo, llm=ScriptedLLM(responses=["x"])).build()
        exchange = AsgiExchange({"type": "http.disconnect"})

        await exchange.run(app, "/v1/graphs")

        assert exchange.status == 499
        assert b"client_disconnected" in exchange.body

    async def test_times_out_slow_request_body(
        self,
        seeded_repo: SQLiteRepository,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("METHODOS_BODY_READ_TIMEOUT_SECONDS", "0.01")
        app = ApiApplication.from_env(repo=seeded_repo, llm=ScriptedLLM(responses=["x"])).build()
        exchange = AsgiExchange()

        await exchange.run(app, "/v1/graphs", SlowReceive(delay=1.0))

        assert exchange.status == 408
        assert b"request_timeout" in exchange.body

    async def test_stops_processing_after_partial_body_disconnect(
        self,
        seeded_repo: SQLiteRepository,
    ) -> None:
        app = ApiApplication.from_env(repo=seeded_repo, llm=ScriptedLLM(responses=["x"])).build()
        exchange = AsgiExchange(
            {"type": "http.request", "body": b'{"id":', "more_body": True},
            {"type": "http.disconnect"},
        )

        await exchange.run(app, "/v1/graphs")

        assert exchange.status == 499
        assert b"client_disconnected" in exchange.body

    async def test_passes_through_non_http_scopes(self) -> None:
        recorder = RecordingSend()
        middleware = RequestHardeningMiddleware(
            RecordingApp(),
            authenticator=ApiKeyAuthenticator(),
            rate_limiter=InMemoryRateLimiter(),
            errors=ErrorResponder(),
            rate_limit_per_minute=0,
            max_body_bytes=10,
            body_read_timeout_seconds=1.0,
            body_read_total_timeout_seconds=5.0,
        )

        await middleware({"type": "websocket"}, ScriptedReceive(), recorder)

        assert recorder.messages == [{"type": "app.called", "scope": "websocket"}]

    async def test_parallel_reads_keep_request_correlation(
        self,
        seeded_repo: SQLiteRepository,
    ) -> None:
        app = ApiApplication.from_env(repo=seeded_repo, llm=ScriptedLLM(responses=["x"])).build()
        with TestClient(app) as concurrent_client:
            responses = await asyncio.gather(
                *(asyncio.to_thread(concurrent_client.get, "/v1/graphs/g1") for _ in range(24))
            )
        assert all(response.status_code == 200 for response in responses)
        request_ids = {response.headers["x-request-id"] for response in responses}
        assert len(request_ids) == len(responses)

    def test_rate_limit_returns_retryable_429(
        self,
        seeded_repo: SQLiteRepository,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("METHODOS_RATE_LIMIT_PER_MINUTE", "1")
        app = ApiApplication.from_env(repo=seeded_repo, llm=ScriptedLLM(responses=["x"])).build()
        with TestClient(app) as limited_client:
            assert limited_client.get("/v1/graphs/g1").status_code == 200
            response = limited_client.get("/v1/graphs/g1")
            assert response.status_code == 429
            assert response.headers["retry-after"] == "60"

    def test_negative_rate_limit_configuration_fails_fast(
        self,
        seeded_repo: SQLiteRepository,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("METHODOS_RATE_LIMIT_PER_MINUTE", "-1")
        with pytest.raises(ValueError, match="non-negative"):
            ApiApplication.from_env(repo=seeded_repo, llm=ScriptedLLM()).build()

    def test_configured_cors_allows_declared_origin(
        self,
        seeded_repo: SQLiteRepository,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("METHODOS_CORS_ORIGINS", "https://console.example")
        app = ApiApplication.from_env(repo=seeded_repo, llm=ScriptedLLM(responses=["x"])).build()
        with TestClient(app) as cors_client:
            response = cors_client.options(
                "/v1/graphs/g1",
                headers={
                    "origin": "https://console.example",
                    "access-control-request-method": "GET",
                    "access-control-request-headers": "if-match",
                },
            )
            assert response.status_code == 200
            assert response.headers["access-control-allow-origin"] == "https://console.example"
            assert "if-match" in response.headers["access-control-allow-headers"]


class TestCorsWithAuthentication(ServiceTestCase):
    ORIGIN = "https://console.example"
    KEY = "cors-test-key-0123456789"

    @pytest.fixture
    def cors_client(
        self, seeded_repo: SQLiteRepository, monkeypatch: pytest.MonkeyPatch
    ) -> Iterator[TestClient]:
        """Client of a service with API keys, CORS and a one-request rate limit."""
        monkeypatch.setenv("METHODOS_API_KEYS", self.KEY)
        monkeypatch.setenv("METHODOS_CORS_ORIGINS", self.ORIGIN)
        monkeypatch.setenv("METHODOS_RATE_LIMIT_PER_MINUTE", "1")
        app = ApiApplication.from_env(repo=seeded_repo, llm=ScriptedLLM(responses=["x"])).build()
        with TestClient(app) as test_client:
            yield test_client

    def test_preflight_is_answered_without_api_key(self, cors_client: TestClient) -> None:
        for _ in range(3):
            response = cors_client.options(
                "/v1/graphs/g1",
                headers={
                    "origin": self.ORIGIN,
                    "access-control-request-method": "GET",
                    "access-control-request-headers": "x-api-key",
                },
            )
            assert response.status_code == 200
            assert response.headers["access-control-allow-origin"] == self.ORIGIN

    def test_middleware_rejections_carry_cors_headers(self, cors_client: TestClient) -> None:
        unauthorized = cors_client.get("/v1/graphs/g1", headers={"origin": self.ORIGIN})
        assert unauthorized.status_code == 401
        assert unauthorized.headers["access-control-allow-origin"] == self.ORIGIN
        limited = cors_client.get(
            "/v1/graphs/g1", headers={"origin": self.ORIGIN, "x-api-key": self.KEY}
        )
        assert limited.status_code == 429
        assert limited.headers["access-control-allow-origin"] == self.ORIGIN
        too_large = cors_client.post(
            "/v1/graphs",
            content=b"x" * (2 * 1024 * 1024),
            headers={"origin": self.ORIGIN},
        )
        assert too_large.status_code == 413
        assert too_large.headers["access-control-allow-origin"] == self.ORIGIN


class ExplodingRoute:
    """Route handler that fails with an unexpected exception."""

    async def __call__(self) -> None:
        raise RuntimeError("route exploded")


class TestUnhandledRouteErrors(ServiceTestCase, MethodosTestCase):
    KEY = "tenant-key-0123456789abcdef"

    def test_unhandled_error_is_observed_by_the_middleware(
        self, seeded_repo: SQLiteRepository, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("METHODOS_TENANT_KEYS", f"acme:{self.KEY}")
        app = ApiApplication.from_env(repo=seeded_repo, llm=ScriptedLLM()).build()
        app.add_api_route("/v1/explode", ExplodingRoute(), methods=["GET"])
        before = REGISTRY.get_sample_value(
            "methodos_http_requests_total", {"method": "GET", "status": "500"}
        )
        with (
            capture_logs(processors=[structlog.contextvars.merge_contextvars]) as entries,
            TestClient(app) as test_client,
        ):
            response = test_client.get(
                "/v1/explode", headers={"x-api-key": self.KEY, "x-request-id": "boom-1"}
            )
        assert response.status_code == 500
        assert response.json() == {
            "detail": "internal server error",
            "code": "internal_error",
            "request_id": "boom-1",
        }
        assert response.headers["x-request-id"] == "boom-1"
        assert response.headers["x-content-type-options"] == "nosniff"
        after = REGISTRY.get_sample_value(
            "methodos_http_requests_total", {"method": "GET", "status": "500"}
        )
        assert (after or 0) - (before or 0) == 1
        failures = [entry for entry in entries if entry["event"] == "request_failed_unexpectedly"]
        assert [entry["tenant_id"] for entry in failures] == ["acme"]
        completed = [entry for entry in entries if entry["event"] == "http_request_completed"]
        assert [entry["status_code"] for entry in completed] == [500]

    async def test_error_after_response_start_propagates(self) -> None:
        middleware = RequestHardeningMiddleware(
            StartedThenExplodingApp(),
            authenticator=ApiKeyAuthenticator(),
            rate_limiter=InMemoryRateLimiter(),
            errors=ErrorResponder(),
            rate_limit_per_minute=0,
            max_body_bytes=10,
            body_read_timeout_seconds=1.0,
            body_read_total_timeout_seconds=5.0,
        )
        recorder = RecordingSend()
        receive = ScriptedReceive({"type": "http.request", "body": b"", "more_body": False})
        with pytest.raises(RuntimeError, match="stream broke"):
            await middleware(AsgiExchange.post_scope("/v1/stream"), receive, recorder)
        assert [message["type"] for message in recorder.messages] == ["http.response.start"]


class StartedThenExplodingApp:
    """ASGI app that starts a response and then fails."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        del scope, receive
        await send({"type": "http.response.start", "status": 200, "headers": []})
        raise RuntimeError("stream broke")

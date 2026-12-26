"""Tests for `methodos.service.middleware`."""

from __future__ import annotations

import pytest
from starlette.types import Message

from methodos.service.middleware import (
    BufferedReceive,
    InMemoryRateLimiter,
    ObservedSend,
    RequestRejectedError,
)


class ScriptedReceive:
    """ASGI `receive` that returns queued messages in order."""

    def __init__(self, *messages: Message) -> None:
        self.messages = list(messages)

    async def __call__(self) -> Message:
        return self.messages.pop(0)


class RecordingSend:
    """ASGI `send` that records every message."""

    def __init__(self) -> None:
        self.messages: list[Message] = []

    async def __call__(self, message: Message) -> None:
        self.messages.append(message)


class TestBufferedReceive:
    async def test_replays_body_once_then_delegates(self) -> None:
        receive = ScriptedReceive(
            {"type": "http.request", "body": b"ab", "more_body": True},
            {"type": "http.request", "body": b"cd", "more_body": False},
            {"type": "http.disconnect"},
        )
        buffered = await BufferedReceive.read(receive, max_bytes=4, timeout=1.0)
        assert await buffered() == {"type": "http.request", "body": b"abcd", "more_body": False}
        assert await buffered() == {"type": "http.disconnect"}

    async def test_ignores_non_bytes_chunks(self) -> None:
        receive = ScriptedReceive({"type": "http.request", "body": None, "more_body": False})
        buffered = await BufferedReceive.read(receive, max_bytes=4, timeout=1.0)
        assert buffered.body == b""

    async def test_rejects_oversized_body(self) -> None:
        receive = ScriptedReceive({"type": "http.request", "body": b"abcde", "more_body": False})
        with pytest.raises(RequestRejectedError) as raised:
            await BufferedReceive.read(receive, max_bytes=4, timeout=1.0)
        assert raised.value.status_code == 413
        assert raised.value.code == "request_too_large"

    async def test_rejects_disconnect(self) -> None:
        receive = ScriptedReceive({"type": "http.disconnect"})
        with pytest.raises(RequestRejectedError) as raised:
            await BufferedReceive.read(receive, max_bytes=4, timeout=1.0)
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
        limiter.windows["a"].append(-1000.0)
        assert await limiter.consume_rate_limit("a", 1) == (True, 60)
        assert len(limiter.windows["a"]) == 1

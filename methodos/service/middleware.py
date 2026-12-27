"""Pure-ASGI request hardening: body limits, rate limits, auth and telemetry.

`RequestHardeningMiddleware` wraps the application, inside CORS. For
every HTTP request it assigns a correlation id, reads the body under a size
limit, a per-chunk deadline and a total deadline, applies the rate limit and authentication to
non-public paths, and adds security headers, metrics and a completion log to
every response it lets through or produces.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections import deque
from collections.abc import Mapping
from typing import ClassVar

import structlog
from fastapi import HTTPException, Request
from opentelemetry import trace
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from methodos.service.errors import ErrorResponder
from methodos.service.metrics import AUTH_FAILURES, HTTP_LATENCY, HTTP_REQUESTS
from methodos.service.security import ApiKeyAuthenticator, RequestValidator
from methodos.storage import RateLimiter

__all__ = [
    "BufferedReceive",
    "InMemoryRateLimiter",
    "ObservedSend",
    "RequestHardeningMiddleware",
    "RequestRejectedError",
]

logger = structlog.get_logger(__name__)
request_tracer = trace.get_tracer("methodos.service")


class RequestRejectedError(Exception):
    """Signals that the middleware answers a request without the app.

    Attributes:
        status_code: HTTP status of the error response.
        detail: Error message.
        code: Stable error code.
        headers: Extra response headers.
    """

    def __init__(
        self,
        status_code: int,
        detail: object,
        code: str,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        """Initialize the rejection.

        Args:
            status_code: HTTP status of the error response.
            detail: Error message.
            code: Stable error code.
            headers: Extra response headers.
        """
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.code = code
        self.headers = headers


class BufferedReceive:
    """ASGI `receive` that replays a fully read body once, then delegates.

    Attributes:
        receive: The server's `receive` callable.
        body: The complete request body.
        replayed: Whether the body has been handed to the application.
    """

    def __init__(self, receive: Receive, body: bytes) -> None:
        """Initialize the replay.

        Args:
            receive: The server's `receive` callable.
            body: The complete request body.
        """
        self.receive = receive
        self.body = body
        self.replayed = False

    @classmethod
    async def read(
        cls, receive: Receive, *, max_bytes: int, timeout: float, total_timeout: float
    ) -> BufferedReceive:
        """Read the whole request body under a size limit and two deadlines.

        The per-message deadline catches stalled clients; the total deadline
        stops a client that trickles a small chunk just before each
        per-message deadline from holding the connection indefinitely.

        Args:
            receive: The server's `receive` callable.
            max_bytes: Largest accepted body.
            timeout: Deadline in seconds for each received message.
            total_timeout: Deadline in seconds for the whole body.

        Returns:
            A receive callable that replays the body.

        Raises:
            RequestRejectedError: 408 when a message or the whole body times
                out, 499 when the client disconnects, 413 when the body
                exceeds `max_bytes`.
        """
        body = bytearray()
        deadline = time.monotonic() + total_timeout
        while True:
            remaining = deadline - time.monotonic()
            try:
                message = await asyncio.wait_for(receive(), min(timeout, remaining))
            except TimeoutError:
                raise RequestRejectedError(
                    408, "request body read timed out", "request_timeout"
                ) from None
            if message["type"] == "http.disconnect":
                raise RequestRejectedError(
                    499,
                    "client disconnected before the request was received",
                    "client_disconnected",
                )
            chunk = message.get("body", b"")
            if isinstance(chunk, bytes):
                if len(body) + len(chunk) > max_bytes:
                    raise RequestRejectedError(
                        413, "request body is too large", "request_too_large"
                    )
                body.extend(chunk)
            if not message.get("more_body", False):
                return cls(receive, bytes(body))

    async def __call__(self) -> Message:
        """Return the buffered body first, then the server's messages."""
        if self.replayed:
            return await self.receive()
        self.replayed = True
        return {"type": "http.request", "body": self.body, "more_body": False}


class ObservedSend:
    """ASGI `send` that hardens and measures the response.

    Attributes:
        send: The server's `send` callable.
        method: Request method, used as a metric label.
        path: Request path, logged on completion.
        request_id: Correlation id echoed in `x-request-id`.
        started_at: `time.perf_counter()` at request start.
        log_completion: Whether to log `http_request_completed`.
        started: Whether the response start has been sent.
        SECURITY_HEADERS: Browser-security headers added to every response.
        METRIC_METHODS: Methods reported as their own metric label; any other
            method is reported as `other`, so clients cannot create series.
    """

    METRIC_METHODS: ClassVar[frozenset[str]] = frozenset(
        {"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"}
    )

    SECURITY_HEADERS: ClassVar[Mapping[str, str]] = {
        "x-content-type-options": "nosniff",
        "x-frame-options": "DENY",
        "referrer-policy": "no-referrer",
        "cache-control": "no-store",
    }

    def __init__(
        self,
        send: Send,
        *,
        method: str,
        path: str,
        request_id: str,
        started_at: float,
        log_completion: bool,
    ) -> None:
        """Initialize the wrapper.

        Args:
            send: The server's `send` callable.
            method: Request method.
            path: Request path.
            request_id: Correlation id.
            started_at: `time.perf_counter()` at request start.
            log_completion: Whether to log `http_request_completed`.
        """
        self.send = send
        self.method = method
        self.path = path
        self.request_id = request_id
        self.started_at = started_at
        self.log_completion = log_completion
        self.started = False

    @classmethod
    def metric_method(cls, method: str) -> str:
        """Return the bounded metric label of a request method.

        Args:
            method: The method exactly as the client sent it.

        Returns:
            `method` when it is a standard method, else `other`.
        """
        return method if method in cls.METRIC_METHODS else "other"

    async def __call__(self, message: Message) -> None:
        """Forward `message`, decorating and measuring the response start."""
        if message["type"] == "http.response.start":
            self.started = True
            headers = MutableHeaders(scope=message)
            headers["x-request-id"] = self.request_id
            for name, value in self.SECURITY_HEADERS.items():
                headers[name] = value
            status_code = message["status"]
            method_label = self.metric_method(self.method)
            HTTP_REQUESTS.labels(method_label, str(status_code)).inc()
            duration = time.perf_counter() - self.started_at
            HTTP_LATENCY.labels(method_label).observe(duration)
            if self.log_completion:
                logger.info(
                    "http_request_completed",
                    request_id=self.request_id,
                    method=self.method,
                    path=self.path,
                    status_code=status_code,
                    duration_seconds=round(duration, 6),
                )
        await self.send(message)


class InMemoryRateLimiter:
    """Process-local sliding one-minute window per key.

    Memory stays bounded: a window never holds more than `limit` entries,
    and buckets idle for a full window are swept at most once per window.

    Attributes:
        windows: Request timestamps of each key within the window.
        swept_at: `time.monotonic()` of the last sweep of idle buckets.
        WINDOW_SECONDS: Window length.
    """

    WINDOW_SECONDS: ClassVar[int] = 60

    def __init__(self) -> None:
        """Initialize empty windows."""
        self.windows: dict[str, deque[float]] = {}
        self.swept_at = time.monotonic()

    async def consume_rate_limit(self, key: str, limit: int) -> tuple[bool, int]:
        """Consume one request in the current window of `key`.

        Args:
            key: Rate-limit bucket.
            limit: Requests allowed per window.

        Returns:
            `(allowed, retry_after_seconds)`.
        """
        now = time.monotonic()
        if now - self.swept_at >= self.WINDOW_SECONDS:
            self.sweep(now)
        window = self.windows.setdefault(key, deque())
        self.expire(window, now)
        allowed = len(window) < limit
        if allowed:
            window.append(now)
        elif not window:
            del self.windows[key]
        return allowed, self.WINDOW_SECONDS

    def expire(self, window: deque[float], now: float) -> bool:
        """Drop timestamps older than the window.

        Args:
            window: Timestamps of one bucket, oldest first.
            now: Current `time.monotonic()`.

        Returns:
            Whether the window is empty afterwards.
        """
        while window and now - window[0] >= self.WINDOW_SECONDS:
            window.popleft()
        return not window

    def sweep(self, now: float) -> None:
        """Remove every bucket whose requests have all left the window.

        Args:
            now: Current `time.monotonic()`.
        """
        idle = [key for key, window in self.windows.items() if self.expire(window, now)]
        for key in idle:
            del self.windows[key]
        self.swept_at = now


class RequestHardeningMiddleware:
    """ASGI middleware applying the service's request policy, inside CORS.

    Attributes:
        app: The wrapped application.
        authenticator: Resolves the tenant and roles of a request.
        rate_limiter: Shared or process-local rate limiter.
        errors: Builds error envelopes.
        rate_limit_per_minute: Requests per minute per client address and
            per API key; 0 disables.
        max_body_bytes: Largest accepted request body.
        body_read_timeout_seconds: Deadline for each request-body message.
        body_read_total_timeout_seconds: Deadline for the whole request body.
        PUBLIC_PATHS: Paths exempt from rate limits and authentication.
    """

    PUBLIC_PATHS: ClassVar[frozenset[str]] = frozenset(
        {"/health", "/ready", "/metrics", "/docs", "/openapi.json", "/redoc"}
    )

    def __init__(
        self,
        app: ASGIApp,
        *,
        authenticator: ApiKeyAuthenticator,
        rate_limiter: RateLimiter,
        errors: ErrorResponder,
        rate_limit_per_minute: int,
        max_body_bytes: int,
        body_read_timeout_seconds: float,
        body_read_total_timeout_seconds: float,
    ) -> None:
        """Initialize the middleware.

        Args:
            app: The wrapped application.
            authenticator: Resolves the tenant and roles of a request.
            rate_limiter: Shared or process-local rate limiter.
            errors: Builds error envelopes.
            rate_limit_per_minute: Requests per minute per client; 0 disables.
            max_body_bytes: Largest accepted request body.
            body_read_timeout_seconds: Deadline for each request-body message.
            body_read_total_timeout_seconds: Deadline for the whole request body.
        """
        self.app = app
        self.authenticator = authenticator
        self.rate_limiter = rate_limiter
        self.errors = errors
        self.rate_limit_per_minute = rate_limit_per_minute
        self.max_body_bytes = max_body_bytes
        self.body_read_timeout_seconds = body_read_timeout_seconds
        self.body_read_total_timeout_seconds = body_read_total_timeout_seconds

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Apply the request policy, then call the application.

        Args:
            scope: ASGI connection scope.
            receive: The server's `receive` callable.
            send: The server's `send` callable.
        """
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        request_id = RequestValidator.request_id(request.headers.get("x-request-id"))
        request.state.request_id = request_id
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            request_id=request_id, method=request.method, path=request.url.path
        )
        try:
            await self.handle(request, receive, send, request_id=request_id)
        finally:
            structlog.contextvars.clear_contextvars()

    async def handle(
        self, request: Request, receive: Receive, send: Send, *, request_id: str
    ) -> None:
        """Admit the request and run the application, or answer the rejection.

        An exception the application raises before starting its response is
        answered here with the 500 envelope, so the response carries the
        correlation and security headers and is counted and logged with the
        request context still bound.

        Args:
            request: The incoming request.
            receive: The server's `receive` callable.
            send: The server's `send` callable.
            request_id: Correlation id of the request.

        Raises:
            Exception: Whatever the application raised after its response
                had started, when no error response can be sent any more.
        """
        scope = request.scope
        started_at = time.perf_counter()
        try:
            buffered = await self.admit(request, receive)
        except RequestRejectedError as rejection:
            logger.info(
                "http_request_rejected",
                request_id=request_id,
                method=request.method,
                path=request.url.path,
                status_code=rejection.status_code,
                code=rejection.code,
            )
            response = self.errors.response(
                request, rejection.status_code, rejection.detail, rejection.code, rejection.headers
            )
            rejected_send = ObservedSend(
                send,
                method=request.method,
                path=request.url.path,
                request_id=request_id,
                started_at=started_at,
                log_completion=False,
            )
            await response(scope, receive, rejected_send)
            return
        observed_send = ObservedSend(
            send,
            method=request.method,
            path=request.url.path,
            request_id=request_id,
            started_at=started_at,
            log_completion=True,
        )
        with request_tracer.start_as_current_span("methodos.http.request") as span:
            span.set_attribute("http.request.method", request.method)
            span.set_attribute("url.path", request.url.path)
            span.set_attribute("methodos.request_id", request_id)
            try:
                await self.app(scope, buffered, observed_send)
            except Exception as exc:
                if observed_send.started:
                    raise
                response = await self.errors.unhandled(request, exc)
                await response(scope, buffered, observed_send)

    async def admit(self, request: Request, receive: Receive) -> BufferedReceive:
        """Read the body and enforce rate limits and authentication.

        Args:
            request: The incoming request.
            receive: The server's `receive` callable.

        Returns:
            A receive callable that replays the body.

        Raises:
            RequestRejectedError: When the request must be answered with an error.
        """
        self.check_declared_length(request)
        buffered = await BufferedReceive.read(
            receive,
            max_bytes=self.max_body_bytes,
            timeout=self.body_read_timeout_seconds,
            total_timeout=self.body_read_total_timeout_seconds,
        )
        if request.url.path in self.PUBLIC_PATHS:
            return buffered
        client_host = request.client.host if request.client else "unknown"
        await self.enforce_rate_limit(f"client:{client_host}")
        if self.authenticator.enabled:
            self.authenticate(request)
            await self.enforce_rate_limit(f"key:{request.headers.get('x-api-key', '')}")
        return buffered

    def check_declared_length(self, request: Request) -> None:
        """Reject a malformed or oversized `content-length` header.

        Args:
            request: The incoming request.

        Raises:
            RequestRejectedError: 413 for an invalid or oversized length.
        """
        content_length = request.headers.get("content-length")
        if content_length is None:
            return
        try:
            declared_length = int(content_length)
        except ValueError:
            declared_length = -1
        if declared_length < 0 or declared_length > self.max_body_bytes:
            raise RequestRejectedError(413, "request body is too large", "request_too_large")

    async def enforce_rate_limit(self, bucket: str) -> None:
        """Consume one request from a rate-limit bucket, when limits are on.

        Every protected request consumes from its client-address bucket
        before authentication, so guessing keys is limited per client. An
        authenticated request also consumes from its API-key bucket. Buckets
        are stored as digests, never as raw keys.

        Args:
            bucket: `client:<host>` or `key:<api key>`.

        Raises:
            RequestRejectedError: 429 with `retry-after` when the bucket is empty.
        """
        if not self.rate_limit_per_minute:
            return
        allowed, retry_after = await self.rate_limiter.consume_rate_limit(
            hashlib.sha256(bucket.encode()).hexdigest(), self.rate_limit_per_minute
        )
        if not allowed:
            raise RequestRejectedError(
                429,
                "rate limit exceeded",
                "rate_limited",
                {"retry-after": str(retry_after)},
            )

    def authenticate(self, request: Request) -> None:
        """Authenticate the request and record its tenant.

        Args:
            request: The incoming request; `request.state.tenant_id` is set.

        Raises:
            RequestRejectedError: 401 or 403 when authentication fails.
        """
        try:
            request.state.tenant_id = self.authenticator.authenticate(request)
        except HTTPException as exc:
            code = "forbidden" if exc.status_code == 403 else "unauthorized"
            AUTH_FAILURES.labels(code).inc()
            raise RequestRejectedError(
                exc.status_code,
                exc.detail,
                code,
                {"www-authenticate": "ApiKey"} if exc.status_code == 401 else None,
            ) from exc
        structlog.contextvars.bind_contextvars(tenant_id=request.state.tenant_id)

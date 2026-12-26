"""Prometheus metrics exported by the service at `/metrics`.

The names are a public contract: `docker/prometheus-rules.yml` and
`docker/grafana-dashboard.json` reference them.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

__all__ = [
    "AUTH_FAILURES",
    "EVOLUTION_JOBS",
    "EVOLUTION_WORKER",
    "HTTP_LATENCY",
    "HTTP_REQUESTS",
]

HTTP_REQUESTS = Counter(
    "methodos_http_requests_total",
    "Total HTTP requests handled by methodos.",
    ["method", "status"],
)
HTTP_LATENCY = Histogram(
    "methodos_http_request_duration_seconds",
    "HTTP request duration in seconds.",
    ["method"],
)
AUTH_FAILURES = Counter(
    "methodos_auth_failures_total",
    "Authentication and authorization failures by stable reason.",
    ["reason"],
)
EVOLUTION_JOBS = Gauge(
    "methodos_evolution_jobs",
    "Evolution jobs by queue state.",
    ["state"],
)
EVOLUTION_WORKER = Gauge(
    "methodos_evolution_worker",
    "Evolution worker liveness signals.",
    ["state"],
)

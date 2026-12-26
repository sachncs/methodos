"""Run a bounded concurrent HTTP smoke/load check against a Methodos service."""

from __future__ import annotations

import argparse
import asyncio
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import httpx


@dataclass(slots=True)
class LoadSamples:
    """Latencies and failure descriptions collected during a check.

    Attributes:
        latencies: Seconds taken by each request that received a response.
        failures: One description per failed request.
    """

    latencies: list[float] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True, kw_only=True)
class HttpLoadSmoke:
    """Issue bounded repeated request rounds or a duration-capped soak check.

    Attributes:
        url: URL requested with `GET`.
        requests: Requests issued per round.
        concurrency: Maximum requests in flight at once.
        timeout: Per-request timeout in seconds.
        rounds: Number of rounds when no duration is set.
        duration_seconds: Optional soak duration that replaces `rounds`.
        transport: Optional transport override (used by tests).
    """

    url: str = "http://127.0.0.1:8000/health"
    requests: int = 1000
    concurrency: int = 25
    timeout: float = 5.0
    rounds: int = 1
    duration_seconds: float | None = None
    transport: httpx.AsyncBaseTransport | None = None

    MAX_TOTAL_REQUESTS = 100_000
    MAX_DURATION_SECONDS = 3600

    @staticmethod
    def percentile(values: Sequence[float], fraction: float) -> float:
        """Return a nearest-rank percentile from non-empty latency samples."""
        if not values:
            raise ValueError("values must not be empty")
        ordered = sorted(values)
        index = min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)
        return ordered[index]

    @classmethod
    def from_argv(cls, argv: Sequence[str] | None = None) -> HttpLoadSmoke:
        """Parse and validate command-line arguments into a check.

        Args:
            argv: Arguments to parse; `None` reads `sys.argv`.

        Returns:
            The configured check.
        """
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--url", default="http://127.0.0.1:8000/health")
        parser.add_argument("--requests", type=int, default=1000)
        parser.add_argument("--concurrency", type=int, default=25)
        parser.add_argument("--timeout", type=float, default=5.0)
        parser.add_argument("--rounds", type=int, default=1)
        parser.add_argument(
            "--duration-seconds",
            type=float,
            help="run repeated request rounds for at most this duration (max 3600 seconds)",
        )
        args = parser.parse_args(argv)
        if args.requests < 1 or args.concurrency < 1 or args.rounds < 1 or args.timeout <= 0:
            parser.error(
                "requests, concurrency, and rounds must be positive; timeout must be positive"
            )
        if args.duration_seconds is None and args.requests * args.rounds > cls.MAX_TOTAL_REQUESTS:
            parser.error("requests multiplied by rounds must not exceed 100000")
        if args.duration_seconds is not None and not (
            0 < args.duration_seconds <= cls.MAX_DURATION_SECONDS
        ):
            parser.error("duration-seconds must be positive and at most 3600")
        return cls(
            url=args.url,
            requests=args.requests,
            concurrency=min(args.concurrency, args.requests),
            timeout=args.timeout,
            rounds=args.rounds,
            duration_seconds=args.duration_seconds,
        )

    def validate(self) -> None:
        """Reject limits outside the bounded range.

        Raises:
            ValueError: If any limit is non-positive or exceeds its cap.
        """
        if self.requests < 1 or self.concurrency < 1 or self.timeout <= 0 or self.rounds < 1:
            raise ValueError(
                "requests, concurrency, and rounds must be positive; timeout must be positive"
            )
        if self.duration_seconds is not None and self.duration_seconds <= 0:
            raise ValueError("duration_seconds must be positive")
        if self.duration_seconds is not None and self.duration_seconds > self.MAX_DURATION_SECONDS:
            raise ValueError("duration_seconds must not exceed 3600")
        if self.duration_seconds is None and self.requests * self.rounds > self.MAX_TOTAL_REQUESTS:
            raise ValueError("total requests must not exceed 100000")

    async def request_once(
        self,
        client: httpx.AsyncClient,
        semaphore: asyncio.Semaphore,
        samples: LoadSamples,
    ) -> None:
        """Issue one bounded request and record its latency or failure.

        httpx reports every transport, timeout and protocol failure as an
        `httpx.HTTPError`, so only those count as failed requests; any other
        exception is a defect in the probe itself and aborts the check.
        """
        async with semaphore:
            started = time.perf_counter()
            try:
                response = await client.get(self.url)
                elapsed = time.perf_counter() - started
                samples.latencies.append(elapsed)
                if response.status_code != 200:
                    samples.failures.append(f"HTTP {response.status_code}: {response.text[:120]}")
            except httpx.HTTPError as exc:
                samples.failures.append(f"{type(exc).__name__}: {exc}")

    def keep_going(self, completed_rounds: int, started_soak: float) -> bool:
        """Return whether another round should start."""
        if self.duration_seconds is not None:
            return completed_rounds == 0 or time.monotonic() - started_soak < self.duration_seconds
        return completed_rounds < self.rounds

    async def execute(self) -> int:
        """Run the check, print a summary, and return a shell exit status.

        Raises:
            ValueError: If the configured limits are out of range.
        """
        self.validate()
        concurrency = min(self.concurrency, self.requests)
        started_all = time.perf_counter()
        semaphore = asyncio.Semaphore(concurrency)
        samples = LoadSamples()

        async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client:
            started_soak = time.monotonic()
            completed_rounds = 0
            while self.keep_going(completed_rounds, started_soak):
                await asyncio.gather(
                    *(self.request_once(client, semaphore, samples) for _ in range(self.requests))
                )
                completed_rounds += 1
                if completed_rounds * self.requests >= self.MAX_TOTAL_REQUESTS:
                    break

        total_requests = self.requests * completed_rounds
        succeeded = total_requests - len(samples.failures)
        elapsed_all = time.perf_counter() - started_all
        latencies = samples.latencies
        p95 = self.percentile(latencies, 0.95) if latencies else float("nan")
        p99 = self.percentile(latencies, 0.99) if latencies else float("nan")
        throughput = succeeded / elapsed_all if elapsed_all > 0 else 0.0
        print(
            f"requests={total_requests} rounds={completed_rounds} succeeded={succeeded} "
            f"failed={len(samples.failures)} "
            f"throughput_per_second={throughput:.2f} p95_seconds={p95:.4f} p99_seconds={p99:.4f}"
        )
        for failure in samples.failures[:5]:
            print(f"failure: {failure}", file=sys.stderr)
        return 1 if samples.failures else 0

    def run(self) -> int:
        """Run the load smoke check and return a shell exit status."""
        return asyncio.run(self.execute())


if __name__ == "__main__":
    raise SystemExit(HttpLoadSmoke.from_argv().run())

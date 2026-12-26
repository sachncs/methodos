"""Tests for the bounded HTTP load probe."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from scripts.http_load_smoke import HttpLoadSmoke


class StatusHandler:
    """`httpx.MockTransport` handler answering every request with one status."""

    def __init__(self, status_code: int, text: str = "") -> None:
        self.status_code = status_code
        self.text = text

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(self.status_code, text=self.text)


class ExplodingHandler:
    """`httpx.MockTransport` handler raising a configurable error."""

    def __init__(self, error: Exception) -> None:
        self.error = error

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        raise self.error


class TestPercentile:
    def test_uses_nearest_rank(self) -> None:
        assert HttpLoadSmoke.percentile([0.1, 0.2, 0.3, 0.4], 0.95) == 0.4
        with pytest.raises(ValueError, match="not be empty"):
            HttpLoadSmoke.percentile([], 0.95)


class TestExecute:
    def test_reports_successes(self, capsys: pytest.CaptureFixture[str]) -> None:
        check = HttpLoadSmoke(
            url="https://example.test/health",
            requests=8,
            concurrency=3,
            timeout=1,
            rounds=2,
            transport=httpx.MockTransport(StatusHandler(200)),
        )

        result = asyncio.run(check.execute())

        assert result == 0
        output = capsys.readouterr().out
        assert "requests=16" in output
        assert "rounds=2" in output
        assert "succeeded=16" in output
        assert "failed=0" in output
        assert "p99_seconds=" in output

    def test_returns_failure_for_non_200(self, capsys: pytest.CaptureFixture[str]) -> None:
        check = HttpLoadSmoke(
            url="https://example.test/health",
            requests=2,
            concurrency=1,
            timeout=1,
            rounds=2,
            transport=httpx.MockTransport(StatusHandler(503, "unavailable")),
        )

        result = asyncio.run(check.execute())

        assert result == 1
        captured = capsys.readouterr()
        assert "failed=4" in captured.out
        assert "HTTP 503" in captured.err

    def test_supports_duration_capped_soak(self, capsys: pytest.CaptureFixture[str]) -> None:
        check = HttpLoadSmoke(
            url="https://example.test/health",
            requests=2,
            concurrency=1,
            timeout=1,
            duration_seconds=0.01,
            transport=httpx.MockTransport(StatusHandler(200)),
        )

        result = asyncio.run(check.execute())

        assert result == 0
        output = capsys.readouterr().out
        assert "succeeded=" in output
        assert "failed=0" in output
        assert "rounds=" in output

    def test_counts_transport_failures(self, capsys: pytest.CaptureFixture[str]) -> None:
        check = HttpLoadSmoke(
            url="https://example.test/health",
            requests=2,
            concurrency=1,
            timeout=1,
            transport=httpx.MockTransport(ExplodingHandler(httpx.ConnectError("transport down"))),
        )

        result = asyncio.run(check.execute())

        assert result == 1
        captured = capsys.readouterr()
        assert "failed=2" in captured.out
        assert "ConnectError: transport down" in captured.err

    def test_probe_defects_abort_the_check(self) -> None:
        check = HttpLoadSmoke(
            url="https://example.test/health",
            requests=1,
            concurrency=1,
            timeout=1,
            transport=httpx.MockTransport(ExplodingHandler(RuntimeError("probe bug"))),
        )

        with pytest.raises(RuntimeError, match="probe bug"):
            asyncio.run(check.execute())

    def test_run_wraps_execute(self, capsys: pytest.CaptureFixture[str]) -> None:
        check = HttpLoadSmoke(
            url="https://example.test/health",
            requests=1,
            concurrency=1,
            transport=httpx.MockTransport(StatusHandler(200)),
        )

        assert check.run() == 0
        assert "requests=1" in capsys.readouterr().out

    @pytest.mark.parametrize(
        ("requests", "concurrency", "timeout", "rounds"),
        [
            (0, 1, 1, 1),
            (100001, 1, 1, 1),
            (1000, 1, 1, 101),
            (1, 0, 1, 1),
            (1, 1, 0, 1),
            (1, 1, 1, 0),
        ],
    )
    def test_rejects_invalid_limits(
        self, requests: int, concurrency: int, timeout: float, rounds: int
    ) -> None:
        check = HttpLoadSmoke(
            url="https://example.test/health",
            requests=requests,
            concurrency=concurrency,
            timeout=timeout,
            rounds=rounds,
        )
        with pytest.raises(ValueError):
            asyncio.run(check.execute())

    @pytest.mark.parametrize("duration_seconds", [0, -1, 3601])
    def test_rejects_invalid_duration(self, duration_seconds: float) -> None:
        check = HttpLoadSmoke(
            url="https://example.test/health",
            requests=1,
            concurrency=1,
            timeout=1,
            duration_seconds=duration_seconds,
        )
        with pytest.raises(ValueError):
            asyncio.run(check.execute())


class TestFromArgv:
    def test_defaults(self) -> None:
        check = HttpLoadSmoke.from_argv([])
        assert check == HttpLoadSmoke()

    def test_caps_concurrency_at_requests(self) -> None:
        check = HttpLoadSmoke.from_argv(["--requests", "4", "--concurrency", "9"])
        assert (check.requests, check.concurrency) == (4, 4)

    @pytest.mark.parametrize(
        "argv",
        [
            ["--requests", "0"],
            ["--requests", "100001"],
            ["--duration-seconds", "3601"],
        ],
    )
    def test_rejects_invalid_arguments(self, argv: list[str]) -> None:
        with pytest.raises(SystemExit) as raised:
            HttpLoadSmoke.from_argv(argv)
        assert raised.value.code == 2

"""Crash-aware worker that drives durable evolution jobs to a terminal state."""

from __future__ import annotations

import asyncio
import time
from typing import Protocol, runtime_checkable

import structlog
from opentelemetry import trace

from methodos.jobs.models import EvolutionJob, EvolutionWorkerHealth, JobLeaseLostError
from methodos.jobs.store import JobStore

__all__ = [
    "EvolutionJobExecutor",
    "EvolutionJobWorker",
]

logger = structlog.get_logger(__name__)
job_tracer = trace.get_tracer("methodos.jobs")


@runtime_checkable
class EvolutionJobExecutor(Protocol):
    """Injected environment-specific evolution execution strategy."""

    async def execute(self, job: EvolutionJob) -> None:
        """Execute one claimed job or raise an operational failure.

        Args:
            job: The claimed job.
        """
        ...


class EvolutionJobWorker:
    """Crash-aware worker that drives jobs from queued to terminal state.

    Attributes:
        store: Durable job store the worker claims from.
        executor: Strategy that performs the evolution for a claimed job.
        max_attempts: Claims after which a failing job is marked failed.
        lease_seconds: Duration of each claimed or renewed lease.
        running: Whether `run_forever` is active.
        last_heartbeat: Time of the most recent liveness heartbeat.
        consecutive_errors: Loop iterations that failed in a row.
        last_error: Exception type name of the latest loop failure.
    """

    def __init__(
        self,
        store: JobStore,
        executor: EvolutionJobExecutor,
        *,
        max_attempts: int = 3,
        lease_seconds: float = 300.0,
    ) -> None:
        """Configure a worker with durable storage and an injected executor.

        Args:
            store: Durable job store the worker claims from.
            executor: Strategy that performs the evolution for a claimed job.
            max_attempts: Claims after which a failing job is marked failed.
            lease_seconds: Duration of each claimed or renewed lease.

        Raises:
            ValueError: If `max_attempts` or `lease_seconds` is not positive.
        """
        if max_attempts <= 0:
            raise ValueError("max_attempts must be positive")
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        self.store = store
        self.executor = executor
        self.max_attempts = max_attempts
        self.lease_seconds = lease_seconds
        self.running = False
        self.last_heartbeat: float | None = None
        self.consecutive_errors = 0
        self.last_error: str | None = None

    def health(self) -> EvolutionWorkerHealth:
        """Return a snapshot suitable for liveness metrics and probes.

        Returns:
            The current worker health.
        """
        return EvolutionWorkerHealth(
            running=self.running,
            last_heartbeat=self.last_heartbeat,
            consecutive_errors=self.consecutive_errors,
            last_error=self.last_error,
        )

    def owns_lease(self, job: EvolutionJob) -> bool:
        """Return whether `job` carries a lease this worker must renew.

        Args:
            job: The claimed job.

        Returns:
            `True` when the job was claimed with a lease token.
        """
        return bool(job.lease_token)

    async def renew_lease(self, job: EvolutionJob) -> None:
        """Renew the lease of `job` until cancelled or ownership is lost.

        A failed renewal is retried on the next interval while the lease is
        still live, so a transient storage error does not abandon a healthy
        job. Renewal stops only when the store reports the lease lost or when
        the lease would expire before the next attempt.

        Args:
            job: The claimed job whose lease is renewed.

        Raises:
            JobLeaseLostError: If the store reports that the lease was lost,
                or renewal kept failing until the lease was about to expire.
        """
        if job.lease_token is None:
            return
        interval = max(0.01, min(1.0, self.lease_seconds / 3))
        expires_at = job.lease_expires_at or time.time() + self.lease_seconds
        while True:
            self.last_heartbeat = time.time()
            await asyncio.sleep(interval)
            self.last_heartbeat = time.time()
            expires_at = await self.renew_once(job, job.lease_token, expires_at, interval)

    async def renew_once(
        self, job: EvolutionJob, lease_token: str, expires_at: float, interval: float
    ) -> float:
        """Attempt one lease renewal, tolerating transient storage errors.

        Args:
            job: The claimed job whose lease is renewed.
            lease_token: Fencing token of the current lease.
            expires_at: Expiry of the lease as last confirmed by the store.
            interval: Seconds until the next renewal attempt.

        Returns:
            The lease expiry after this attempt: the renewed expiry on
            success, or the unchanged `expires_at` after a retryable error.

        Raises:
            JobLeaseLostError: If the store reports that the lease was lost,
                or the renewal failed and the lease expires before the next
                attempt.
        """
        with job_tracer.start_as_current_span("methodos.job.renew_lease") as span:
            span.set_attribute("methodos.job_id", job.job_id)
            try:
                renewed = await self.store.renew_lease(
                    job.job_id,
                    lease_token,
                    lease_seconds=self.lease_seconds,
                )
            except JobLeaseLostError:
                raise
            except Exception as exc:
                if time.time() + interval >= expires_at:
                    logger.error(
                        "evolution_job_lease_renewal_exhausted",
                        job_id=job.job_id,
                        error=type(exc).__name__,
                    )
                    raise JobLeaseLostError(
                        f"lease renewal failed until expiry for evolution job {job.job_id!r}"
                    ) from exc
                logger.warning(
                    "evolution_job_lease_renewal_failed",
                    job_id=job.job_id,
                    error=type(exc).__name__,
                )
                return expires_at
        return renewed.lease_expires_at or time.time() + self.lease_seconds

    async def heartbeat(self) -> None:
        """Refresh worker liveness until cancelled while a non-leased job runs."""
        while True:
            self.last_heartbeat = time.time()
            logger.debug("evolution_worker_heartbeat", heartbeat=self.last_heartbeat)
            await asyncio.sleep(1.0)

    async def execute_with_lease(self, job: EvolutionJob) -> None:
        """Execute a job while fencing and renewing its durable lease.

        Jobs without a renewable lease run alongside a liveness heartbeat.

        Args:
            job: The claimed job.

        Raises:
            JobLeaseLostError: If the lease is lost before execution finishes.
        """
        execution_task = asyncio.create_task(self.executor.execute(job))
        if not self.owns_lease(job):
            heartbeat_task = asyncio.create_task(self.heartbeat())
            try:
                await execution_task
            finally:
                await self.stop_tasks(execution_task, heartbeat_task)
            return
        renewal_task = asyncio.create_task(self.renew_lease(job))
        try:
            done, _ = await asyncio.wait(
                {execution_task, renewal_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if renewal_task in done:
                renewal_task.result()
                logger.warning("evolution_job_lease_renewal_stopped", job_id=job.job_id)
                raise JobLeaseLostError(f"lease lost for evolution job {job.job_id!r}")
            await execution_task
        finally:
            await self.stop_tasks(execution_task, renewal_task)

    @staticmethod
    async def stop_tasks(*tasks: asyncio.Task[None]) -> None:
        """Cancel unfinished tasks and wait for all of them to settle.

        Args:
            *tasks: Tasks to stop.
        """
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def run_once(self) -> bool:
        """Claim and execute one job.

        Returns:
            `False` when the queue is empty, otherwise `True`.

        Raises:
            JobLeaseLostError: If the worker lost the job lease mid-execution.
            asyncio.CancelledError: If the worker is cancelled mid-execution.
        """
        await self.store.recover_expired(max_attempts=self.max_attempts)
        job = await self.claim()
        if job is None:
            return False
        with (
            structlog.contextvars.bound_contextvars(
                job_id=job.job_id, graph_id=job.graph_id, tenant_id=job.tenant_id
            ),
            job_tracer.start_as_current_span("methodos.job.execute") as span,
        ):
            span.set_attribute("methodos.job_id", job.job_id)
            span.set_attribute("methodos.graph_id", job.graph_id)
            span.set_attribute("methodos.job.attempt", job.attempt_count)
            outcome = await self.process(job)
            span.set_attribute("methodos.outcome", outcome)
        return True

    async def claim(self) -> EvolutionJob | None:
        """Claim the next queued job without orphaning it on cancellation.

        The store call is shielded: a claim transaction already in flight
        (for example in a worker thread) commits even when the awaiting task
        is cancelled. On cancellation the worker waits for the claim to
        settle and hands any claimed job straight back before re-raising.

        Returns:
            The claimed job, or `None` when the queue is empty.

        Raises:
            asyncio.CancelledError: If the worker is cancelled while claiming.
        """
        claiming = asyncio.ensure_future(self.store.claim_next(lease_seconds=self.lease_seconds))
        try:
            return await asyncio.shield(claiming)
        except asyncio.CancelledError:
            await self.release_abandoned_claim(claiming)
            raise

    async def release_abandoned_claim(self, claiming: asyncio.Future[EvolutionJob | None]) -> None:
        """Wait for an interrupted claim to settle and release what it claimed.

        Args:
            claiming: The shielded claim that the cancelled worker abandoned.
        """
        try:
            job = await claiming
        except Exception:
            logger.exception("evolution_job_abandoned_claim_failed")
            return
        if job is not None:
            await self.release_after_cancellation(job)

    async def process(self, job: EvolutionJob) -> str:
        """Execute a claimed job and persist its outcome.

        Args:
            job: The claimed job.

        Returns:
            The persisted outcome: `succeeded`, `queued` (retry) or `failed`.

        Raises:
            JobLeaseLostError: If the worker lost the job lease mid-execution.
            asyncio.CancelledError: If the worker is cancelled mid-execution.
        """
        logger.info(
            "evolution_job_started",
            job_id=job.job_id,
            graph_id=job.graph_id,
            attempt_count=job.attempt_count,
        )
        try:
            await self.execute_with_lease(job)
        except asyncio.CancelledError:
            trace.get_current_span().set_attribute("methodos.outcome", "cancelled")
            await self.release_after_cancellation(job)
            raise
        except JobLeaseLostError:
            trace.get_current_span().set_attribute("methodos.outcome", "lease_lost")
            logger.warning("evolution_job_abandoned_after_lease_loss", job_id=job.job_id)
            raise
        except Exception:
            logger.exception(
                "evolution_job_execution_failed",
                job_id=job.job_id,
                attempt_count=job.attempt_count,
            )
            return await self.record_failure(job)
        await self.store.update(
            job.job_id,
            status="succeeded",
            detail="evolution completed",
            lease_token=job.lease_token,
        )
        logger.info("evolution_job_succeeded", job_id=job.job_id, graph_id=job.graph_id)
        return "succeeded"

    async def release_after_cancellation(self, job: EvolutionJob) -> None:
        """Hand a job back to the queue after the worker itself was cancelled.

        Worker cancellation means shutdown or redeploy, not a decision about
        the job, so the job is requeued for another worker, or marked failed
        once `max_attempts` claims are used up, the same way an expired
        lease is recovered. A failure to persist this is logged rather than
        raised, so the original cancellation propagates; the lease then
        expires and `recover_expired` requeues the job.

        Args:
            job: The claimed job the worker was running.
        """
        retry = job.attempt_count < self.max_attempts
        status = "queued" if retry else "failed"
        detail = "worker cancelled; retrying" if retry else "worker cancelled; retry limit reached"
        try:
            await self.store.update(
                job.job_id, status=status, detail=detail, lease_token=job.lease_token
            )
        except Exception:
            logger.exception("evolution_job_release_not_persisted", job_id=job.job_id)
        else:
            logger.info(
                "evolution_job_released_after_cancellation",
                job_id=job.job_id,
                status=status,
                attempt_count=job.attempt_count,
            )

    async def record_failure(self, job: EvolutionJob) -> str:
        """Requeue a failed job, or mark it failed once attempts are exhausted.

        Args:
            job: The job whose execution raised.

        Returns:
            The persisted status: `queued` or `failed`.
        """
        if job.attempt_count < self.max_attempts:
            await self.store.update(
                job.job_id,
                status="queued",
                detail="evolution retry scheduled",
                lease_token=job.lease_token,
            )
            logger.info(
                "evolution_job_retry_scheduled",
                job_id=job.job_id,
                attempt_count=job.attempt_count,
            )
            return "queued"
        await self.store.update(
            job.job_id,
            status="failed",
            detail="evolution execution failed",
            lease_token=job.lease_token,
        )
        logger.error(
            "evolution_job_failed",
            job_id=job.job_id,
            attempt_count=job.attempt_count,
        )
        return "failed"

    async def run_forever(
        self,
        stop_event: asyncio.Event,
        *,
        poll_interval: float = 1.0,
    ) -> None:
        """Process jobs until `stop_event` is set or the task is cancelled.

        Args:
            stop_event: Event that stops the loop when set.
            poll_interval: Seconds to wait after an empty or failed iteration.

        Raises:
            ValueError: If `poll_interval` is not positive.
        """
        if poll_interval <= 0:
            raise ValueError("poll_interval must be positive")
        self.running = True
        logger.info("evolution_worker_started", poll_interval=poll_interval)
        try:
            while not stop_event.is_set():
                self.last_heartbeat = time.time()
                try:
                    processed = await self.run_once()
                    self.consecutive_errors = 0
                    self.last_error = None
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self.consecutive_errors += 1
                    self.last_error = type(exc).__name__
                    logger.exception(
                        "evolution_worker_loop_failed",
                        consecutive_errors=self.consecutive_errors,
                        error=self.last_error,
                    )
                    processed = False
                if not processed:
                    try:
                        await asyncio.wait_for(stop_event.wait(), timeout=poll_interval)
                    except TimeoutError:
                        continue
        finally:
            self.running = False
            logger.info("evolution_worker_stopped")

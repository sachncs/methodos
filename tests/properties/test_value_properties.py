"""Property tests for `TokenTail`, `RetryPolicy` and the acceptance gates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import pairwise

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from methodos.domain.text import TokenTail
from methodos.evolution.gate import MeanScoreGate, PairedBootstrapGate
from methodos.evolution.rollout import RolloutBatch, RolloutResult
from methodos.llm.retry import RetryPolicy
from methodos.storage import Task, Trajectory

SCORES = st.floats(min_value=0.0, max_value=1.0, allow_nan=False)
SEEDS = st.integers(min_value=0, max_value=2**32)


class HintedError(Exception):
    """Provider-style error carrying response headers."""

    def __init__(self, headers: Mapping[str, str]) -> None:
        super().__init__("rate limited")
        self.headers = headers


class ValueStrategies:
    """Hypothesis strategies for retry policies and rollout batches."""

    @staticmethod
    @st.composite
    def retry_policy(draw: st.DrawFn) -> RetryPolicy:
        """Generate a valid policy whose cap is at least its initial delay."""
        backoff = draw(st.floats(min_value=0.0, max_value=10.0, allow_nan=False))
        cap = draw(st.floats(min_value=backoff, max_value=backoff + 60.0, allow_nan=False))
        return RetryPolicy(
            max_retries=draw(st.integers(min_value=0, max_value=8)),
            backoff_seconds=backoff,
            max_backoff_seconds=cap,
        )

    @staticmethod
    def batch(scores: Sequence[float]) -> RolloutBatch:
        """Return a batch with one result per score on tasks `q0, q1, ...`."""
        return RolloutBatch(
            results=tuple(
                RolloutResult(
                    trajectory=Trajectory(task=Task(query=f"q{index}"), steps=(), score=score),
                    success=score == 1.0,
                )
                for index, score in enumerate(scores)
            )
        )


class TestTokenTailProperties:
    """`TokenTail.truncate` keeps a suffix within the character budget."""

    @given(text=st.text(max_size=400), max_tokens=st.integers(min_value=0, max_value=120))
    def test_output_is_bounded_suffix(self, text: str, max_tokens: int) -> None:
        tail = TokenTail(max_tokens)
        result = tail.truncate(text)
        assert len(result) <= tail.char_budget
        assert text.endswith(result)
        assert len(result) == min(len(text), tail.char_budget)

    @given(max_tokens=st.integers(max_value=-1))
    def test_negative_budget_rejected(self, max_tokens: int) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            TokenTail(max_tokens)


class TestRetryPolicyProperties:
    """`RetryPolicy.delay` grows monotonically, is capped and honours hints."""

    @given(policy=ValueStrategies.retry_policy(), attempts=st.integers(min_value=1, max_value=40))
    def test_backoff_monotone_and_capped(self, policy: RetryPolicy, attempts: int) -> None:
        error = RuntimeError("transient")
        delays = [policy.delay(error, attempt) for attempt in range(attempts)]
        assert all(earlier <= later for earlier, later in pairwise(delays))
        assert all(0.0 <= delay <= policy.max_backoff_seconds for delay in delays)
        assert delays[0] == policy.backoff_seconds

    @given(
        policy=ValueStrategies.retry_policy(),
        attempt=st.integers(min_value=0, max_value=20),
        hint=st.floats(min_value=0.0, max_value=1000.0, allow_nan=False),
    )
    def test_retry_after_honoured_within_cap(
        self, policy: RetryPolicy, attempt: int, hint: float
    ) -> None:
        unhinted = policy.delay(RuntimeError("transient"), attempt)
        hinted = policy.delay(HintedError({"Retry-After": repr(hint)}), attempt)
        assert hinted == min(policy.max_backoff_seconds, max(unhinted, hint))
        assert unhinted <= hinted <= policy.max_backoff_seconds

    @given(policy=ValueStrategies.retry_policy(), attempt=st.integers(min_value=0, max_value=20))
    def test_waits_only_between_attempts(self, policy: RetryPolicy, attempt: int) -> None:
        expected = attempt < policy.max_retries and policy.backoff_seconds > 0
        assert policy.should_wait(attempt) is expected


class TestGateProperties:
    """Statistical properties of the acceptance gates."""

    @settings(max_examples=40, deadline=None)
    @given(
        candidate=st.lists(SCORES, min_size=1, max_size=12),
        offsets=st.lists(SCORES, min_size=12, max_size=12),
        seed=SEEDS,
    )
    def test_paired_bootstrap_is_deterministic_for_seed(
        self, candidate: list[float], offsets: list[float], seed: int
    ) -> None:
        candidate_batch = ValueStrategies.batch(candidate)
        incumbent_batch = ValueStrategies.batch(offsets[: len(candidate)])
        first = PairedBootstrapGate(resamples=200, seed=seed)
        second = PairedBootstrapGate(resamples=200, seed=seed)
        differences = first.differences(candidate=candidate_batch, incumbent=incumbent_batch)
        bound = first.lower_bound(differences)
        assert bound == second.lower_bound(differences)
        # Resampled means stay within the observed range up to float rounding.
        assert min(differences) - 1e-9 <= bound <= max(differences) + 1e-9
        decision = first.accepts(candidate=candidate_batch, incumbent=incumbent_batch)
        assert decision is second.accepts(candidate=candidate_batch, incumbent=incumbent_batch)
        assert decision is (bound > 0.0)

    @settings(max_examples=40, deadline=None)
    @given(scores=st.lists(SCORES, max_size=12), seed=SEEDS)
    def test_paired_bootstrap_rejects_identical_batches(
        self, scores: list[float], seed: int
    ) -> None:
        batch = ValueStrategies.batch(scores)
        assert not PairedBootstrapGate(resamples=200, seed=seed).accepts(
            candidate=batch, incumbent=batch
        )

    @settings(max_examples=40, deadline=None)
    @given(
        incumbent=st.lists(
            st.floats(min_value=0.0, max_value=0.5, allow_nan=False), min_size=1, max_size=12
        ),
        delta=st.floats(min_value=0.1, max_value=0.5, allow_nan=False),
        seed=SEEDS,
    )
    def test_paired_bootstrap_accepts_uniform_improvement(
        self, incumbent: list[float], delta: float, seed: int
    ) -> None:
        candidate = [score + delta for score in incumbent]
        assert PairedBootstrapGate(resamples=200, seed=seed).accepts(
            candidate=ValueStrategies.batch(candidate), incumbent=ValueStrategies.batch(incumbent)
        )

    @given(candidate=st.lists(SCORES, max_size=12), incumbent=st.lists(SCORES, max_size=12))
    def test_mean_score_gate_is_greater_or_equal_rule(
        self, candidate: list[float], incumbent: list[float]
    ) -> None:
        candidate_batch = ValueStrategies.batch(candidate)
        incumbent_batch = ValueStrategies.batch(incumbent)
        accepted = MeanScoreGate().accepts(candidate=candidate_batch, incumbent=incumbent_batch)
        assert accepted is (candidate_batch.mean_score >= incumbent_batch.mean_score)

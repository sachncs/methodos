"""Tests for the multi-seed paired comparison and its bootstrap CI."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from eval.hotpotqa.compare import (
    CompareCommand,
    MetricDelta,
    PairedComparison,
    PercentileInterval,
)
from eval.hotpotqa.records import RunDirectory, RunMode, RunRecord
from tests.eval.support import EvalTestCase


class TestPercentileInterval:
    def test_quantile_interpolates_between_ranks(self) -> None:
        ordered = [1.0, 2.0, 3.0, 4.0, 5.0]
        assert PercentileInterval.quantile(ordered, 0.0) == 1.0
        assert PercentileInterval.quantile(ordered, 0.25) == 2.0
        assert PercentileInterval.quantile(ordered, 0.375) == 2.5
        assert PercentileInterval.quantile(ordered, 1.0) == 5.0

    def test_single_value(self) -> None:
        assert PercentileInterval.quantile([7.0], 0.5) == 7.0

    def test_bounds_sorts_and_takes_central_mass(self) -> None:
        sample = [float(value) for value in range(1, 102)]
        random.Random(0).shuffle(sample)
        assert PercentileInterval.bounds(sample, 0.95) == pytest.approx((3.5, 98.5))


class TestPairedComparison(EvalTestCase):
    """Hand-computed example.

    Seed 0, tasks a-d: baseline EM 1,0,0,1 / F1 1,.5,0,1;
    treatment EM 1,1,0,1 / F1 1,1,.5,1. Per-task EM deltas 0,1,0,0 (mean .25),
    F1 deltas 0,.5,.5,0 (mean .25).

    Seed 1: baseline EM 0,0,0,1 / F1 0,0,0,1; treatment EM 1,1,0,1 /
    F1 1,1,0,1. EM deltas 1,1,0,0 and F1 deltas 1,1,0,0 (mean .5).

    Pooled over both seeds, per-task EM deltas .5,1,0,0 (mean .375) and F1
    deltas .5,.75,.25,0 (mean .375).
    """

    def seed0(self) -> tuple[RunRecord, RunRecord]:
        """Return the seed-0 baseline and treatment runs."""
        return (
            self.record(
                mode=RunMode.BASELINE,
                seed=0,
                scores={"a": (1, 1), "b": (0, 0.5), "c": (0, 0), "d": (1, 1)},
            ),
            self.record(
                mode=RunMode.GRAPH_GUIDED,
                seed=0,
                scores={"a": (1, 1), "b": (1, 1), "c": (0, 0.5), "d": (1, 1)},
            ),
        )

    def seed1(self) -> tuple[RunRecord, RunRecord]:
        """Return the seed-1 baseline and treatment runs (tasks reordered)."""
        return (
            self.record(
                mode=RunMode.BASELINE,
                seed=1,
                scores={"d": (1, 1), "c": (0, 0), "b": (0, 0), "a": (0, 0)},
            ),
            self.record(
                mode=RunMode.GRAPH_GUIDED,
                seed=1,
                scores={"c": (0, 0), "a": (1, 1), "d": (1, 1), "b": (1, 1)},
            ),
        )

    def test_single_seed_deltas(self) -> None:
        baseline, treatment = self.seed0()
        report = PairedComparison(
            baseline=(baseline,), treatment=(treatment,), resamples=500
        ).compute()
        em, f1 = report.metrics
        assert (em.metric, em.baseline, em.treatment, em.delta) == ("em", 0.5, 0.75, 0.25)
        assert (f1.metric, f1.baseline, f1.treatment, f1.delta) == ("f1", 0.625, 0.875, 0.25)
        assert report.task_count == 4
        assert (report.baseline_mode, report.treatment_mode) == ("baseline", "graph-guided")

    def test_multi_seed_pools_per_task_deltas(self) -> None:
        b0, t0 = self.seed0()
        b1, t1 = self.seed1()
        comparison = PairedComparison(baseline=(b1, b0), treatment=(t0, t1), resamples=2000)
        pairs = comparison.pairs()
        assert [baseline.manifest.seed for baseline, _ in pairs] == [0, 1]
        assert PairedComparison.task_deltas(pairs, "em") == [0.5, 1.0, 0.0, 0.0]
        assert PairedComparison.task_deltas(pairs, "f1") == [0.5, 0.75, 0.25, 0.0]

        report = comparison.compute()
        em, f1 = report.metrics
        assert em.delta == pytest.approx(0.375)
        assert em.baseline == pytest.approx(0.375)
        assert em.treatment == pytest.approx(0.75)
        assert f1.delta == pytest.approx(0.375)
        assert [seed.seed for seed in report.seeds] == [0, 1]
        assert report.seeds[1].baseline_em == 0.25
        for metric in (em, f1):
            assert 0.0 <= metric.ci_low <= metric.delta <= metric.ci_high <= 1.0

    def test_ci_is_deterministic_for_a_fixed_seed(self) -> None:
        b0, t0 = self.seed0()
        first = PairedComparison(baseline=(b0,), treatment=(t0,), resamples=300).compute()
        second = PairedComparison(baseline=(b0,), treatment=(t0,), resamples=300).compute()
        assert first == second

    def test_constant_deltas_have_a_degenerate_ci(self) -> None:
        baseline = self.record(mode=RunMode.BASELINE, seed=0, scores={"a": (0, 0), "b": (0, 0)})
        treatment = self.record(
            mode=RunMode.GRAPH_GUIDED, seed=0, scores={"a": (1, 1), "b": (1, 1)}
        )
        report = PairedComparison(
            baseline=(baseline,), treatment=(treatment,), resamples=200
        ).compute()
        assert report.metrics[0] == MetricDelta("em", 0.0, 1.0, 1.0, 1.0, 1.0)

    def test_two_task_ci_spans_both_outcomes(self) -> None:
        # Deltas 0 and 1: the resampled means are 0, .5 or 1, and with 10 000
        # resamples both extremes land inside the 2.5% tails.
        baseline = self.record(mode=RunMode.BASELINE, seed=0, scores={"a": (0, 0), "b": (0, 0)})
        treatment = self.record(
            mode=RunMode.GRAPH_GUIDED, seed=0, scores={"a": (1, 1), "b": (0, 0)}
        )
        em = PairedComparison(baseline=(baseline,), treatment=(treatment,)).compute().metrics[0]
        assert (em.delta, em.ci_low, em.ci_high) == (0.5, 0.0, 1.0)

    def test_rejects_no_runs(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            PairedComparison(baseline=(), treatment=()).pairs()

    def test_rejects_repeated_seed(self) -> None:
        b0, t0 = self.seed0()
        with pytest.raises(ValueError, match="one run per seed"):
            PairedComparison(baseline=(b0, b0), treatment=(t0,)).pairs()

    def test_rejects_mismatched_seeds(self) -> None:
        b0, _ = self.seed0()
        _, t1 = self.seed1()
        with pytest.raises(ValueError, match="seeds differ"):
            PairedComparison(baseline=(b0,), treatment=(t1,)).pairs()

    def test_rejects_different_task_ids(self) -> None:
        b0, _ = self.seed0()
        other = self.record(mode=RunMode.GRAPH_GUIDED, seed=0, scores={"a": (1, 1)})
        with pytest.raises(ValueError, match="different task ids"):
            PairedComparison(baseline=(b0,), treatment=(other,)).pairs()


class TestComparisonReport(EvalTestCase):
    def test_markdown_tables(self) -> None:
        baseline = self.record(mode=RunMode.BASELINE, seed=0, scores={"a": (0, 0), "b": (0, 0)})
        treatment = self.record(
            mode=RunMode.GRAPH_GUIDED, seed=0, scores={"a": (1, 1), "b": (1, 1)}
        )
        report = PairedComparison(
            baseline=(baseline,), treatment=(treatment,), resamples=100
        ).compute()
        markdown = report.to_markdown()
        assert "| Metric | baseline | graph-guided | Delta | 95% CI |" in markdown
        assert "| EM | 0.0000 | 1.0000 | +1.0000 | [+1.0000, +1.0000] |" in markdown
        assert f"| 0 | `{baseline.manifest.run_id}` | `{treatment.manifest.run_id}` |" in markdown
        assert "1 seed(s) x 2 tasks" in markdown


class TestCompareCommand(EvalTestCase):
    def test_from_argv(self) -> None:
        command = CompareCommand.from_argv(
            ["--baseline", "b0", "b1", "--treatment", "t0", "t1", "--output", "out"]
        )
        assert command.baseline == (Path("b0"), Path("b1"))
        assert command.treatment == (Path("t0"), Path("t1"))
        assert (command.output, command.resamples, command.bootstrap_seed) == (
            Path("out"),
            10_000,
            0,
        )

    def test_execute_writes_json_and_markdown(
        self, results_dir: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        writer = RunDirectory(root=results_dir)
        baseline = writer.write(
            self.record(mode=RunMode.BASELINE, seed=0, scores={"a": (0, 0.5), "b": (1, 1)})
        )
        treatment = writer.write(
            self.record(mode=RunMode.GRAPH_GUIDED, seed=0, scores={"a": (1, 1), "b": (1, 1)})
        )
        output = results_dir / "comparison"
        command = CompareCommand.from_argv(
            [
                "--baseline",
                str(baseline),
                "--treatment",
                str(treatment),
                "--output",
                str(output),
                "--resamples",
                "50",
                "--bootstrap-seed",
                "9",
            ]
        )
        report = command.execute()

        decoded = json.loads((output / "comparison.json").read_text())
        assert decoded["bootstrap_seed"] == 9
        assert decoded["resamples"] == 50
        assert decoded["metrics"][0]["delta"] == 0.5
        assert decoded["metrics"][1]["delta"] == 0.25
        assert (output / "comparison.md").read_text() == report.to_markdown()
        assert capsys.readouterr().out.endswith(report.to_markdown())

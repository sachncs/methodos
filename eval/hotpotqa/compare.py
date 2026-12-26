"""Multi-seed paired comparison of two HotpotQA arms with bootstrap CIs.

Usage (one baseline and one treatment run directory per seed)::

    python -m eval.hotpotqa.compare \
        --baseline eval/results/<baseline-seed0> eval/results/<baseline-seed1> \
        --treatment eval/results/<guided-seed0> eval/results/<guided-seed1> \
        --output eval/results/comparison-<name>

Runs are paired by seed. Every run must cover the same task ids. The CI is a
paired percentile bootstrap that resamples task ids with replacement; each
task's delta is first averaged across seeds, so seeds are weighted equally
and the per-task pairing across arms and seeds is preserved.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, ClassVar

import structlog

from eval.hotpotqa.records import RunDirectory, RunRecord
from methodos.logs import LoggingConfigurator

logger = structlog.get_logger(__name__)


class PercentileInterval:
    """Percentile interval of a sample with linear interpolation."""

    @staticmethod
    def quantile(ordered: Sequence[float], q: float) -> float:
        """Return the `q` quantile of an ascending, non-empty sample.

        Uses linear interpolation between closest ranks (numpy's default).

        Args:
            ordered: Sample sorted ascending.
            q: Quantile in `[0, 1]`.

        Returns:
            The interpolated quantile.
        """
        position = q * (len(ordered) - 1)
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        weight = position - lower
        return ordered[lower] + (ordered[upper] - ordered[lower]) * weight

    @classmethod
    def bounds(cls, sample: Sequence[float], confidence: float) -> tuple[float, float]:
        """Return the central `confidence` interval of `sample`.

        Args:
            sample: Non-empty sample in any order.
            confidence: Interval mass, e.g. `0.95`.

        Returns:
            `(low, high)` quantiles at `(1 - confidence) / 2` and its complement.
        """
        ordered = sorted(sample)
        tail = (1.0 - confidence) / 2.0
        return cls.quantile(ordered, tail), cls.quantile(ordered, 1.0 - tail)


@dataclass(frozen=True, slots=True)
class MetricDelta:
    """Pooled treatment-minus-baseline delta for one metric.

    Attributes:
        metric: `em` or `f1`.
        baseline: Baseline mean, averaged over seeds.
        treatment: Treatment mean, averaged over seeds.
        delta: `treatment - baseline`.
        ci_low: Lower bound of the bootstrap CI of `delta`.
        ci_high: Upper bound of the bootstrap CI of `delta`.
    """

    metric: str
    baseline: float
    treatment: float
    delta: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True, slots=True)
class SeedComparison:
    """Per-seed means for both arms.

    Attributes:
        seed: Seed shared by the paired runs.
        baseline_run_id: Baseline run id.
        treatment_run_id: Treatment run id.
        baseline_em: Baseline mean EM.
        treatment_em: Treatment mean EM.
        baseline_f1: Baseline mean F1.
        treatment_f1: Treatment mean F1.
    """

    seed: int
    baseline_run_id: str
    treatment_run_id: str
    baseline_em: float
    treatment_em: float
    baseline_f1: float
    treatment_f1: float


@dataclass(frozen=True, slots=True)
class ComparisonReport:
    """Outcome of a `PairedComparison`.

    Attributes:
        baseline_mode: Mode recorded in the baseline manifests.
        treatment_mode: Mode recorded in the treatment manifests.
        task_count: Number of paired tasks per seed.
        task_ids_sha256: Digest of the shared task ids.
        resamples: Bootstrap resamples drawn.
        bootstrap_seed: Seed of the bootstrap RNG.
        confidence: CI mass.
        metrics: Pooled EM and F1 deltas.
        seeds: Per-seed means.
    """

    baseline_mode: str
    treatment_mode: str
    task_count: int
    task_ids_sha256: str
    resamples: int
    bootstrap_seed: int
    confidence: float
    metrics: tuple[MetricDelta, ...]
    seeds: tuple[SeedComparison, ...]

    def to_json_dict(self) -> dict[str, Any]:
        """Return the report as a JSON-serializable dictionary."""
        return asdict(self)

    def to_markdown(self) -> str:
        """Return the report as Markdown tables."""
        percent = f"{self.confidence:.0%}"
        lines = [
            f"# HotpotQA paired comparison: {self.treatment_mode} vs {self.baseline_mode}",
            "",
            f"{len(self.seeds)} seed(s) x {self.task_count} tasks; paired bootstrap "
            f"{percent} CI over task ids ({self.resamples} resamples, seed {self.bootstrap_seed}).",
            "",
            f"| Metric | {self.baseline_mode} | {self.treatment_mode} | Delta | {percent} CI |",
            "|---|---|---|---|---|",
        ]
        for metric in self.metrics:
            lines.append(
                f"| {metric.metric.upper()} | {metric.baseline:.4f} | {metric.treatment:.4f} "
                f"| {metric.delta:+.4f} | [{metric.ci_low:+.4f}, {metric.ci_high:+.4f}] |"
            )
        lines += [
            "",
            "| Seed | Baseline run | Treatment run | Baseline EM | Treatment EM "
            "| Baseline F1 | Treatment F1 |",
            "|---|---|---|---|---|---|---|",
        ]
        for seed in self.seeds:
            lines.append(
                f"| {seed.seed} | `{seed.baseline_run_id}` | `{seed.treatment_run_id}` "
                f"| {seed.baseline_em:.4f} | {seed.treatment_em:.4f} "
                f"| {seed.baseline_f1:.4f} | {seed.treatment_f1:.4f} |"
            )
        return "\n".join(lines) + "\n"

    def write(self, directory: Path) -> tuple[Path, Path]:
        """Write `comparison.json` and `comparison.md` to `directory`.

        Args:
            directory: Output directory, created if missing.

        Returns:
            The JSON and Markdown paths.
        """
        directory.mkdir(parents=True, exist_ok=True)
        json_path = directory / "comparison.json"
        markdown_path = directory / "comparison.md"
        json_path.write_text(
            json.dumps(self.to_json_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        markdown_path.write_text(self.to_markdown(), encoding="utf-8")
        logger.info("eval_comparison_written", path=str(directory))
        return json_path, markdown_path


@dataclass(frozen=True, slots=True, kw_only=True)
class PairedComparison:
    """Compares two arms over the same task ids across seeds.

    Attributes:
        baseline: Baseline runs, one per seed.
        treatment: Treatment runs, one per seed.
        resamples: Bootstrap resamples.
        bootstrap_seed: Seed of the bootstrap RNG.
        confidence: CI mass.
    """

    baseline: tuple[RunRecord, ...]
    treatment: tuple[RunRecord, ...]
    resamples: int = 10_000
    bootstrap_seed: int = 0
    confidence: float = 0.95

    METRICS: ClassVar[tuple[str, ...]] = ("em", "f1")

    def pairs(self) -> list[tuple[RunRecord, RunRecord]]:
        """Return `(baseline, treatment)` pairs matched by seed, ordered by seed.

        Raises:
            ValueError: If there are no runs, seeds repeat or do not match
                across arms, or any run covers different task ids.
        """
        if not self.baseline:
            raise ValueError("at least one baseline and one treatment run are required")
        baseline_by_seed = {run.manifest.seed: run for run in self.baseline}
        treatment_by_seed = {run.manifest.seed: run for run in self.treatment}
        if len(baseline_by_seed) != len(self.baseline) or len(treatment_by_seed) != len(
            self.treatment
        ):
            raise ValueError("each arm must have exactly one run per seed")
        if baseline_by_seed.keys() != treatment_by_seed.keys():
            raise ValueError(
                f"seeds differ: baseline {sorted(baseline_by_seed)}, "
                f"treatment {sorted(treatment_by_seed)}"
            )
        task_ids = {result.task_id for result in self.baseline[0].results}
        for run in (*self.baseline, *self.treatment):
            if {result.task_id for result in run.results} != task_ids:
                raise ValueError(f"run {run.manifest.run_id} covers different task ids")
        return [
            (baseline_by_seed[seed], treatment_by_seed[seed]) for seed in sorted(baseline_by_seed)
        ]

    @classmethod
    def task_deltas(cls, pairs: Sequence[tuple[RunRecord, RunRecord]], metric: str) -> list[float]:
        """Return each task's treatment-minus-baseline delta averaged over seeds.

        Args:
            pairs: Seed-matched run pairs over the same task ids.
            metric: `em` or `f1`.

        Returns:
            One delta per task id, ordered by task id.
        """
        tables = [
            (baseline.scores_by_task(), treatment.scores_by_task()) for baseline, treatment in pairs
        ]
        task_ids = sorted(tables[0][0])
        return [
            sum(
                getattr(treatment[task_id], metric) - getattr(baseline[task_id], metric)
                for baseline, treatment in tables
            )
            / len(tables)
            for task_id in task_ids
        ]

    def bootstrap(self, deltas: Sequence[float], rng: random.Random) -> tuple[float, float]:
        """Return the percentile CI of the mean of `deltas`.

        Args:
            deltas: Per-task deltas.
            rng: Seeded RNG shared across metrics.

        Returns:
            `(low, high)` bounds.
        """
        size = len(deltas)
        means = [sum(rng.choices(deltas, k=size)) / size for _ in range(self.resamples)]
        return PercentileInterval.bounds(means, self.confidence)

    def compute(self) -> ComparisonReport:
        """Compute pooled deltas with bootstrap CIs and per-seed means.

        Returns:
            The comparison report.

        Raises:
            ValueError: If the runs cannot be paired (see `pairs`).
        """
        pairs = self.pairs()
        rng = random.Random(self.bootstrap_seed)
        summaries = [(baseline.summary(), treatment.summary()) for baseline, treatment in pairs]
        metrics = []
        for metric in self.METRICS:
            deltas = self.task_deltas(pairs, metric)
            low, high = self.bootstrap(deltas, rng)
            baseline_mean = sum(getattr(b, metric) for b, _ in summaries) / len(summaries)
            treatment_mean = sum(getattr(t, metric) for _, t in summaries) / len(summaries)
            metrics.append(
                MetricDelta(
                    metric=metric,
                    baseline=baseline_mean,
                    treatment=treatment_mean,
                    delta=sum(deltas) / len(deltas),
                    ci_low=low,
                    ci_high=high,
                )
            )
        seeds = tuple(
            SeedComparison(
                seed=baseline.seed,
                baseline_run_id=baseline.run_id,
                treatment_run_id=treatment.run_id,
                baseline_em=baseline.em,
                treatment_em=treatment.em,
                baseline_f1=baseline.f1,
                treatment_f1=treatment.f1,
            )
            for baseline, treatment in summaries
        )
        first = pairs[0]
        report = ComparisonReport(
            baseline_mode=first[0].manifest.mode.value,
            treatment_mode=first[1].manifest.mode.value,
            task_count=len(first[0].results),
            task_ids_sha256=first[0].manifest.task_ids_sha256,
            resamples=self.resamples,
            bootstrap_seed=self.bootstrap_seed,
            confidence=self.confidence,
            metrics=tuple(metrics),
            seeds=seeds,
        )
        logger.info(
            "eval_comparison_computed",
            seeds=len(seeds),
            tasks=report.task_count,
            em_delta=metrics[0].delta,
            f1_delta=metrics[1].delta,
        )
        return report


@dataclass(frozen=True, slots=True, kw_only=True)
class CompareCommand:
    """`python -m eval.hotpotqa.compare`: compare run directories.

    Attributes:
        baseline: Baseline run directories.
        treatment: Treatment run directories.
        output: Directory for `comparison.json` and `comparison.md`.
        resamples: Bootstrap resamples.
        bootstrap_seed: Seed of the bootstrap RNG.
    """

    baseline: tuple[Path, ...]
    treatment: tuple[Path, ...]
    output: Path
    resamples: int = 10_000
    bootstrap_seed: int = 0

    @classmethod
    def from_argv(cls, argv: Sequence[str] | None = None) -> CompareCommand:
        """Build the command from command-line arguments.

        Args:
            argv: Arguments to parse; `None` reads `sys.argv`.

        Returns:
            The configured command.
        """
        parser = argparse.ArgumentParser(
            description="Paired multi-seed comparison of HotpotQA runs with bootstrap CIs."
        )
        parser.add_argument("--baseline", type=Path, nargs="+", required=True)
        parser.add_argument("--treatment", type=Path, nargs="+", required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--resamples", type=int, default=10_000)
        parser.add_argument("--bootstrap-seed", type=int, default=0)
        arguments = parser.parse_args(argv)
        return cls(
            baseline=tuple(arguments.baseline),
            treatment=tuple(arguments.treatment),
            output=arguments.output,
            resamples=arguments.resamples,
            bootstrap_seed=arguments.bootstrap_seed,
        )

    def execute(self) -> ComparisonReport:
        """Load the runs, compare them, write the report and print the Markdown.

        Returns:
            The comparison report.
        """
        report = PairedComparison(
            baseline=tuple(RunDirectory.load(path) for path in self.baseline),
            treatment=tuple(RunDirectory.load(path) for path in self.treatment),
            resamples=self.resamples,
            bootstrap_seed=self.bootstrap_seed,
        ).compute()
        report.write(self.output)
        print(report.to_markdown(), end="")
        return report

    def run(self) -> None:
        """CLI entry: configure logging, then `execute`."""
        LoggingConfigurator.from_env().configure()
        self.execute()


if __name__ == "__main__":
    CompareCommand.from_argv().run()

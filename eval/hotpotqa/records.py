"""Run manifests and on-disk run records for the HotpotQA harness.

Every evaluation run writes one directory, `<results>/<run_id>/`, holding:

- `manifest.json`: everything needed to reproduce the run (`RunManifest`).
- `results.jsonl`: one `EvalResult` per task.
- `summary.json`: aggregate EM and F1 (`RunSummary`).
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar

import structlog

from eval.hotpotqa.scoring import AnswerScorer, EvalResult

logger = structlog.get_logger(__name__)

DEFAULT_RESULTS_DIR: Path = Path(__file__).resolve().parents[1] / "results"


class RunMode(StrEnum):
    """Which arm of the comparison a run belongs to."""

    BASELINE = "baseline"
    GRAPH_GUIDED = "graph-guided"


@dataclass(frozen=True, slots=True)
class GitState:
    """The checkout a run was produced from.

    Attributes:
        commit: `git rev-parse HEAD`, or `unknown` outside a git checkout.
        dirty: Whether `git status --porcelain` reported changes; `None` when
            it could not be determined.
    """

    commit: str
    dirty: bool | None


@dataclass(frozen=True, slots=True, kw_only=True)
class GitRevision:
    """Reads the current commit and dirty flag with read-only git commands.

    Attributes:
        directory: Working directory for the git commands.
        executable: Git executable name or path.
    """

    directory: Path = Path(__file__).resolve().parent
    executable: str = "git"

    UNKNOWN: ClassVar[str] = "unknown"
    TIMEOUT_SECONDS: ClassVar[float] = 10.0

    def read(self) -> GitState:
        """Return the checkout's commit and dirty flag.

        Returns:
            The git state; `unknown` and `None` when git is unavailable or the
            directory is not a checkout.
        """
        commit = self.output("rev-parse", "HEAD")
        if commit is None:
            return GitState(commit=self.UNKNOWN, dirty=None)
        status = self.output("status", "--porcelain")
        return GitState(commit=commit, dirty=None if status is None else bool(status))

    def output(self, *arguments: str) -> str | None:
        """Run one git command and return its stripped stdout.

        Args:
            *arguments: Git subcommand and its arguments.

        Returns:
            The output, or `None` if git failed or could not be started.
        """
        try:
            completed = subprocess.run(
                [self.executable, *arguments],
                cwd=self.directory,
                capture_output=True,
                text=True,
                check=False,
                timeout=self.TIMEOUT_SECONDS,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            logger.warning("eval_git_unavailable", command=arguments[0], error=str(error))
            return None
        if completed.returncode != 0:
            logger.warning("eval_git_failed", command=arguments[0], returncode=completed.returncode)
            return None
        return completed.stdout.strip()


class TaskIdDigest:
    """Order-independent fingerprint of the task ids a run evaluated."""

    @staticmethod
    def of(task_ids: Iterable[str]) -> str:
        """Return the SHA-256 hex digest of the sorted, newline-joined task ids.

        Args:
            task_ids: Task ids in any order.

        Returns:
            The hex digest; equal for equal id sets regardless of order.
        """
        joined = "\n".join(sorted(task_ids))
        return hashlib.sha256(joined.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True, kw_only=True)
class RunManifest:
    """Everything needed to identify and reproduce one evaluation run.

    Attributes:
        run_id: Unique run id, also the run directory name.
        mode: Baseline or graph-guided.
        model: LLM model identifier.
        seed: Task-order seed.
        n: Number of tasks evaluated.
        dataset_split: Dataset and split the tasks came from.
        task_ids_sha256: `TaskIdDigest` of the evaluated task ids.
        git_commit: Commit of the checkout that produced the run.
        git_dirty: Whether the checkout had uncommitted changes.
        package_version: Installed `methodos` version.
        python_version: Interpreter version.
        created_at: UTC timestamp in ISO 8601.
        guidance: Guidance configuration (graph id, radius, window, ...).
        evolution: Revision and metadata of the evolved graph, or `None` for
            baseline runs. The harness never evolves the graph during a run.
    """

    run_id: str
    mode: RunMode
    model: str
    seed: int
    n: int
    dataset_split: str
    task_ids_sha256: str
    git_commit: str
    git_dirty: bool | None
    package_version: str
    python_version: str
    created_at: str
    guidance: Mapping[str, Any]
    evolution: Mapping[str, Any] | None

    @classmethod
    def create(
        cls,
        *,
        mode: RunMode,
        model: str,
        seed: int,
        task_ids: Sequence[str],
        dataset_split: str,
        git: GitState,
        package_version: str,
        guidance: Mapping[str, Any],
        evolution: Mapping[str, Any] | None,
        now: datetime | None = None,
    ) -> RunManifest:
        """Build a manifest with a fresh run id.

        Args:
            mode: Baseline or graph-guided.
            model: LLM model identifier.
            seed: Task-order seed.
            task_ids: Ids of the evaluated tasks.
            dataset_split: Dataset and split the tasks came from.
            git: Checkout state.
            package_version: Installed `methodos` version.
            guidance: Guidance configuration.
            evolution: Evolved-graph revision and metadata, or `None`.
            now: Creation time; defaults to the current UTC time.

        Returns:
            The manifest.
        """
        created = now if now is not None else datetime.now(UTC)
        run_id = f"{created:%Y%m%dT%H%M%SZ}-{mode.value}-seed{seed}-{uuid.uuid4().hex[:8]}"
        return cls(
            run_id=run_id,
            mode=mode,
            model=model,
            seed=seed,
            n=len(task_ids),
            dataset_split=dataset_split,
            task_ids_sha256=TaskIdDigest.of(task_ids),
            git_commit=git.commit,
            git_dirty=git.dirty,
            package_version=package_version,
            python_version=platform.python_version(),
            created_at=created.isoformat(),
            guidance=dict(guidance),
            evolution=None if evolution is None else dict(evolution),
        )

    def to_json_dict(self) -> dict[str, Any]:
        """Return the manifest as a JSON-serializable dictionary."""
        record = asdict(self)
        record["mode"] = self.mode.value
        return record

    @classmethod
    def from_json_dict(cls, record: Mapping[str, Any]) -> RunManifest:
        """Build a manifest from a dictionary written by `to_json_dict`.

        Args:
            record: Decoded `manifest.json`.

        Returns:
            The manifest.
        """
        evolution = record["evolution"]
        return cls(
            run_id=str(record["run_id"]),
            mode=RunMode(record["mode"]),
            model=str(record["model"]),
            seed=int(record["seed"]),
            n=int(record["n"]),
            dataset_split=str(record["dataset_split"]),
            task_ids_sha256=str(record["task_ids_sha256"]),
            git_commit=str(record["git_commit"]),
            git_dirty=record["git_dirty"],
            package_version=str(record["package_version"]),
            python_version=str(record["python_version"]),
            created_at=str(record["created_at"]),
            guidance=dict(record["guidance"]),
            evolution=None if evolution is None else dict(evolution),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class RunSummary:
    """Aggregate scores for one run, written as `summary.json`.

    Attributes:
        run_id: Run id.
        mode: Baseline or graph-guided.
        seed: Task-order seed.
        n: Number of tasks.
        em: Mean exact match.
        f1: Mean token F1.
    """

    run_id: str
    mode: RunMode
    seed: int
    n: int
    em: float
    f1: float

    def to_json_dict(self) -> dict[str, Any]:
        """Return the summary as a JSON-serializable dictionary."""
        record = asdict(self)
        record["mode"] = self.mode.value
        return record


@dataclass(frozen=True, slots=True, kw_only=True)
class RunRecord:
    """One run's manifest and per-task results.

    Attributes:
        manifest: The run manifest.
        results: Per-task results, in evaluation order.
    """

    manifest: RunManifest
    results: tuple[EvalResult, ...]

    def summary(self) -> RunSummary:
        """Return the run's aggregate EM and F1."""
        aggregates = AnswerScorer.aggregate(self.results)
        return RunSummary(
            run_id=self.manifest.run_id,
            mode=self.manifest.mode,
            seed=self.manifest.seed,
            n=aggregates.n,
            em=aggregates.em,
            f1=aggregates.f1,
        )

    def scores_by_task(self) -> dict[str, EvalResult]:
        """Return the results keyed by task id."""
        return {result.task_id: result for result in self.results}


@dataclass(frozen=True, slots=True, kw_only=True)
class RunDirectory:
    """Writes and reads run directories under one results root.

    Attributes:
        root: Results root; each run gets `root/<run_id>/`.
    """

    root: Path = field(default=DEFAULT_RESULTS_DIR)

    MANIFEST: ClassVar[str] = "manifest.json"
    RESULTS: ClassVar[str] = "results.jsonl"
    SUMMARY: ClassVar[str] = "summary.json"

    def write(self, record: RunRecord) -> Path:
        """Write `record` to `root/<run_id>/`.

        Args:
            record: The run to persist.

        Returns:
            The run directory.

        Raises:
            FileExistsError: If the run directory already exists.
        """
        directory = self.root / record.manifest.run_id
        directory.mkdir(parents=True, exist_ok=False)
        (directory / self.MANIFEST).write_text(
            json.dumps(record.manifest.to_json_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        rows = "".join(
            json.dumps(result.to_json_dict(), sort_keys=True) + "\n" for result in record.results
        )
        (directory / self.RESULTS).write_text(rows, encoding="utf-8")
        summary = record.summary()
        (directory / self.SUMMARY).write_text(
            json.dumps(summary.to_json_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        logger.info(
            "eval_run_written",
            run_id=record.manifest.run_id,
            mode=record.manifest.mode.value,
            path=str(directory),
            em=summary.em,
            f1=summary.f1,
        )
        return directory

    @classmethod
    def load(cls, directory: Path) -> RunRecord:
        """Read a run directory written by `write`.

        Args:
            directory: The run directory.

        Returns:
            The run's manifest and per-task results.
        """
        manifest = RunManifest.from_json_dict(
            json.loads((directory / cls.MANIFEST).read_text(encoding="utf-8"))
        )
        lines = (directory / cls.RESULTS).read_text(encoding="utf-8").splitlines()
        results = tuple(EvalResult.from_json_dict(json.loads(line)) for line in lines if line)
        return RunRecord(manifest=manifest, results=results)

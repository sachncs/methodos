"""Tests for run manifests and run directories."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest

from eval.hotpotqa.records import (
    DEFAULT_RESULTS_DIR,
    GitRevision,
    GitState,
    RunDirectory,
    RunManifest,
    RunMode,
    TaskIdDigest,
)
from eval.hotpotqa.scoring import EvalResult
from tests.eval.support import EvalTestCase


class TestGitRevision:
    def test_reads_the_checkout_commit(self) -> None:
        state = GitRevision().read()
        expected = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        assert state.commit == expected
        assert isinstance(state.dirty, bool)

    def test_unknown_outside_a_checkout(self, tmp_path: Path) -> None:
        assert GitRevision(directory=tmp_path).read() == GitState(commit="unknown", dirty=None)

    def test_unknown_when_git_is_missing(self) -> None:
        state = GitRevision(executable="methodos-no-such-git").read()
        assert state == GitState(commit="unknown", dirty=None)

    def test_dirty_flag_tracks_working_tree(self, tmp_path: Path) -> None:
        for arguments in (
            ["init", "-q"],
            [
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                "commit",
                "-q",
                "--allow-empty",
                "-m",
                "x",
            ],
        ):
            subprocess.run(["git", *arguments], cwd=tmp_path, check=True)
        assert GitRevision(directory=tmp_path).read().dirty is False
        (tmp_path / "new.txt").write_text("x")
        assert GitRevision(directory=tmp_path).read().dirty is True


class TestTaskIdDigest:
    def test_is_order_independent(self) -> None:
        assert TaskIdDigest.of(["b", "a"]) == TaskIdDigest.of(["a", "b"])

    def test_matches_sha256_of_sorted_ids(self) -> None:
        assert TaskIdDigest.of(["b", "a"]) == hashlib.sha256(b"a\nb").hexdigest()


class TestRunManifest(EvalTestCase):
    def test_create_records_reproduction_fields(self) -> None:
        now = datetime(2026, 12, 27, 12, 30, 5, tzinfo=UTC)
        manifest = RunManifest.create(
            mode=RunMode.GRAPH_GUIDED,
            model="gpt-4o-mini",
            seed=3,
            task_ids=["t2", "t1"],
            dataset_split="hotpot_qa/distractor/validation",
            git=GitState(commit="deadbeef", dirty=True),
            package_version="0.2.0",
            guidance={"graph_id": "g", "guidance_hops": 2},
            evolution={"graph_revision": 4},
            now=now,
        )
        assert manifest.run_id.startswith("20261227T123005Z-graph-guided-seed3-")
        assert manifest.n == 2
        assert manifest.task_ids_sha256 == TaskIdDigest.of(["t1", "t2"])
        assert (manifest.git_commit, manifest.git_dirty) == ("deadbeef", True)
        assert manifest.python_version == platform.python_version()
        assert manifest.created_at == "2026-12-27T12:30:05+00:00"
        assert manifest.evolution == {"graph_revision": 4}

    def test_create_defaults_to_now(self) -> None:
        record = self.record(mode=RunMode.BASELINE, seed=0, scores={"a": (1.0, 1.0)})
        created = datetime.fromisoformat(record.manifest.created_at)
        assert (datetime.now(UTC) - created).total_seconds() < 60

    def test_json_round_trip(self) -> None:
        manifest = self.record(mode=RunMode.BASELINE, seed=1, scores={"a": (0.0, 0.5)}).manifest
        decoded = json.loads(json.dumps(manifest.to_json_dict()))
        assert decoded["mode"] == "baseline"
        assert RunManifest.from_json_dict(decoded) == manifest


class TestEvalResultJson:
    def test_round_trip(self) -> None:
        result = EvalResult("1", "Q", "A", "B", True, 0.0, 0.5)
        assert EvalResult.from_json_dict(json.loads(json.dumps(result.to_json_dict()))) == result


class TestRunDirectory(EvalTestCase):
    def test_default_root_is_eval_results(self) -> None:
        assert RunDirectory().root == DEFAULT_RESULTS_DIR
        assert DEFAULT_RESULTS_DIR.parts[-2:] == ("eval", "results")

    def test_write_creates_manifest_results_and_summary(self, results_dir: Path) -> None:
        record = self.record(
            mode=RunMode.GRAPH_GUIDED, seed=2, scores={"a": (1.0, 1.0), "b": (0.0, 0.5)}
        )
        directory = RunDirectory(root=results_dir).write(record)

        assert directory == results_dir / record.manifest.run_id
        manifest = json.loads((directory / "manifest.json").read_text())
        assert manifest["mode"] == "graph-guided"
        assert manifest["seed"] == 2
        assert manifest["n"] == 2
        rows = (directory / "results.jsonl").read_text().splitlines()
        assert [json.loads(row)["task_id"] for row in rows] == ["a", "b"]
        summary = json.loads((directory / "summary.json").read_text())
        assert summary == {
            "run_id": record.manifest.run_id,
            "mode": "graph-guided",
            "seed": 2,
            "n": 2,
            "em": 0.5,
            "f1": 0.75,
        }

    def test_load_round_trips(self, results_dir: Path) -> None:
        record = self.record(mode=RunMode.BASELINE, seed=0, scores={"a": (1.0, 1.0)})
        directory = RunDirectory(root=results_dir).write(record)
        assert RunDirectory.load(directory) == record

    def test_refuses_to_overwrite_a_run(self, results_dir: Path) -> None:
        record = self.record(mode=RunMode.BASELINE, seed=0, scores={"a": (1.0, 1.0)})
        writer = RunDirectory(root=results_dir)
        writer.write(record)
        with pytest.raises(FileExistsError):
            writer.write(record)

    def test_scores_by_task(self) -> None:
        record = self.record(mode=RunMode.BASELINE, seed=0, scores={"a": (1.0, 1.0)})
        assert record.scores_by_task()["a"].em == 1.0

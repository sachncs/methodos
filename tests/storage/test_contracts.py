"""Tests for `methodos.storage.contracts`."""

from __future__ import annotations

from pathlib import Path

import pytest

from methodos.storage import (
    BackupStore,
    FilesystemRepository,
    PostgresRepository,
    RateLimiter,
    Repository,
    ScoredMatch,
    SQLiteRepository,
    StorageComponent,
    Task,
    Trajectory,
)
from tests.conftest import InMemoryRepository


class TestRepositoryProtocol:
    """`Repository` is runtime-checkable; implementations satisfy it."""

    def test_filesystem_repo_satisfies_protocol(self, tmp_path: Path) -> None:
        repo = FilesystemRepository(root=tmp_path)
        assert isinstance(repo, Repository)

    def test_sqlite_repo_satisfies_protocol(self, tmp_path: Path) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "test.db")
        assert isinstance(repo, Repository)

    def test_postgres_repo_satisfies_protocol(self) -> None:
        assert isinstance(PostgresRepository(dsn="postgresql://unused"), Repository)

    def test_in_memory_double_satisfies_protocol(self) -> None:
        assert isinstance(InMemoryRepository(), Repository)


class TestCapabilityProtocols:
    """Rate limiting and backups are separate, backend-specific capabilities."""

    def test_sqlite_offers_rate_limits_and_backups(self, tmp_path: Path) -> None:
        repo = SQLiteRepository(db_path=tmp_path / "test.db")
        assert isinstance(repo, RateLimiter)
        assert isinstance(repo, BackupStore)

    def test_postgres_offers_rate_limits_only(self) -> None:
        repo = PostgresRepository(dsn="postgresql://unused")
        assert isinstance(repo, RateLimiter)
        assert not isinstance(repo, BackupStore)

    def test_filesystem_offers_neither(self, tmp_path: Path) -> None:
        repo = FilesystemRepository(root=tmp_path)
        assert not isinstance(repo, RateLimiter)
        assert not isinstance(repo, BackupStore)


class TestStorageComponent:
    @pytest.mark.parametrize("value", ["a", "graph-1", "v1.2_rc", "A" * 128])
    def test_accepts_safe_names(self, value: str) -> None:
        assert StorageComponent.validate(value, field="tag") == value

    @pytest.mark.parametrize("value", ["", "../escape", ".hidden", "a/b", "A" * 129])
    def test_rejects_unsafe_names(self, value: str) -> None:
        with pytest.raises(ValueError, match="invalid tag"):
            StorageComponent.validate(value, field="tag")


class TestScoredMatch:
    def test_construction(self) -> None:
        sm = ScoredMatch(key="x", score=0.9)
        assert sm.key == "x"
        assert sm.score == 0.9

    def test_is_hashable(self) -> None:
        # Frozen dataclass is hashable.
        s1 = ScoredMatch(key="x", score=0.9)
        s2 = ScoredMatch(key="x", score=0.9)
        assert hash(s1) == hash(s2)


class TestTaskAndTrajectory:
    def test_task_defaults(self) -> None:
        task = Task(query="q")
        assert task.expected is None

    def test_trajectory_with_steps(self) -> None:
        traj = Trajectory(
            task=Task(query="q"),
            steps=(("a", "b"),),
            score=0.5,
        )
        assert traj.steps == (("a", "b"),)
        assert traj.score == 0.5

    def test_trajectory_is_hashable(self) -> None:
        traj = Trajectory(task=Task(query="q"), steps=(), score=0.0)
        # Should be hashable (frozen, slotted).
        hash(traj)

    def test_trajectory_json_round_trip_drops_expected(self) -> None:
        traj = Trajectory(task=Task(query="q", expected="a"), steps=(("s", "o"),), score=0.5)
        body = traj.to_json()
        assert body == '{"task_query": "q", "score": 0.5, "steps": [["s", "o"]]}'
        assert Trajectory.from_json(body) == Trajectory(
            task=Task(query="q"), steps=(("s", "o"),), score=0.5
        )

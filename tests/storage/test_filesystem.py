"""Tests for `methodos.storage.filesystem`."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from methodos.domain.schema import Node, ProceduralGraph
from methodos.storage import (
    CorruptRecordError,
    EvolutionEvent,
    FilesystemRepository,
    GraphAlreadyExistsError,
    GraphRevisionConflictError,
)
from tests.storage.support import StorageSamples


class ReadOnlyQuarantineRepository(FilesystemRepository):
    """Filesystem repository whose quarantine directory cannot be written."""

    def quarantine(self, path: Path) -> Path:
        raise OSError(f"read-only storage: {path}")


class TestFilesystemRepository:
    """FilesystemRepository: JSON files, atomic writes, trajectories."""

    async def test_save_and_load_round_trip(self, tmp_path: Path) -> None:
        repo = FilesystemRepository(root=tmp_path)
        graph = StorageSamples.graph("g1")
        await repo.save_graph(graph)
        loaded = await repo.load_graph("g1")
        assert loaded == graph
        assert loaded.id == "g1"

    async def test_load_missing_raises(self, tmp_path: Path) -> None:
        repo = FilesystemRepository(root=tmp_path)
        with pytest.raises(FileNotFoundError, match="not found"):
            await repo.load_graph("nope")

    async def test_corrupt_graph_is_quarantined(self, tmp_path: Path) -> None:
        repo = FilesystemRepository(root=tmp_path)
        graph_path = tmp_path / "graphs" / "bad" / "graph.json"
        graph_path.parent.mkdir(parents=True)
        graph_path.write_text("{not-json", encoding="utf-8")

        with pytest.raises(CorruptRecordError, match="quarantined"):
            await repo.load_graph("bad")

        assert not graph_path.exists()
        assert len(list(graph_path.parent.joinpath("corrupt").iterdir())) == 1

    async def test_corrupt_graph_reports_quarantine_failure(self, tmp_path: Path) -> None:
        repo = ReadOnlyQuarantineRepository(root=tmp_path)
        graph_path = tmp_path / "graphs" / "bad" / "graph.json"
        graph_path.parent.mkdir(parents=True)
        graph_path.write_text("{not-json", encoding="utf-8")

        with pytest.raises(CorruptRecordError, match="quarantine failed"):
            await repo.load_graph("bad")

    async def test_save_creates_directories(self, tmp_path: Path) -> None:
        repo = FilesystemRepository(root=tmp_path)
        await repo.save_graph(StorageSamples.graph("deep"))
        assert (tmp_path / "graphs" / "deep" / "graph.json").exists()

    async def test_snapshot_writes_to_history(self, tmp_path: Path) -> None:
        repo = FilesystemRepository(root=tmp_path)
        await repo.save_graph(StorageSamples.graph("g"))
        await repo.snapshot("g", "v1")
        assert (tmp_path / "graphs" / "g" / "snapshots" / "v1.json").exists()

    async def test_snapshot_missing_raises(self, tmp_path: Path) -> None:
        repo = FilesystemRepository(root=tmp_path)
        with pytest.raises(FileNotFoundError):
            await repo.snapshot("missing", "v1")

    async def test_snapshot_rejects_unsafe_tag(self, tmp_path: Path) -> None:
        repo = FilesystemRepository(root=tmp_path)
        await repo.save_graph(StorageSamples.graph("g"))
        with pytest.raises(ValueError, match="invalid tag"):
            await repo.snapshot("g", "../escape")

    async def test_snapshot_if_revision_guards_write(self, tmp_path: Path) -> None:
        repo = FilesystemRepository(root=tmp_path)
        await repo.save_graph(StorageSamples.graph("g"))

        await repo.snapshot_if_revision("g", "release-1", expected_revision=0)

        with pytest.raises(GraphRevisionConflictError):
            await repo.snapshot_if_revision("g", "release-2", expected_revision=1)
        assert not (tmp_path / "graphs" / "g" / "snapshots" / "release-2.json").exists()

    async def test_restore_snapshot_advances_revision(self, tmp_path: Path) -> None:
        repo = FilesystemRepository(root=tmp_path)
        await repo.save_graph(StorageSamples.graph("g"))
        await repo.snapshot("g", "v1")
        changed = StorageSamples.graph("g")
        changed.nodes["start"].description = "changed"
        await repo.save_graph(changed)

        restored = await repo.restore_snapshot("g", "v1", expected_revision=1)

        assert restored.revision == 2
        assert restored.nodes["start"].description == ""

    async def test_restore_snapshot_rejects_stale_revision(self, tmp_path: Path) -> None:
        repo = FilesystemRepository(root=tmp_path)
        await repo.save_graph(StorageSamples.graph("g"))
        await repo.snapshot("g", "v1")
        await repo.save_graph(StorageSamples.graph("g"))
        with pytest.raises(GraphRevisionConflictError):
            await repo.restore_snapshot("g", "v1", expected_revision=0)

    async def test_trajectory_rejects_unsafe_split(self, tmp_path: Path) -> None:
        repo = FilesystemRepository(root=tmp_path)
        await repo.save_graph(StorageSamples.graph("g"))
        with pytest.raises(ValueError, match="invalid split"):
            await repo.append_trajectory("g", "../escape", StorageSamples.trajectory("q"))

    async def test_append_and_read_trajectories(self, tmp_path: Path) -> None:
        repo = FilesystemRepository(root=tmp_path)
        await repo.save_graph(StorageSamples.graph("g"))
        await repo.append_trajectory("g", "train", StorageSamples.trajectory("q1"))
        await repo.append_trajectory("g", "train", StorageSamples.trajectory("q2", 0.5))
        trajectories = [t async for t in repo.read_trajectories("g", "train")]
        assert len(trajectories) == 2
        assert trajectories[0].task.query == "q1"
        assert trajectories[0].score == 1.0
        assert trajectories[1].task.query == "q2"
        assert trajectories[1].score == 0.5

    async def test_evolution_events_round_trip(self, tmp_path: Path) -> None:
        repo = FilesystemRepository(root=tmp_path)
        event = EvolutionEvent("g", 1, "accepted", 0.5, 1.0, 2, 1.0)
        await repo.append_evolution_event(event)
        events = [item async for item in repo.read_evolution_events("g")]
        assert events == [event]

    async def test_corrupt_trajectory_log_is_quarantined(self, tmp_path: Path) -> None:
        repo = FilesystemRepository(root=tmp_path)
        await repo.save_graph(StorageSamples.graph("g"))
        trajectory_path = tmp_path / "graphs" / "g" / "trajectories" / "train.jsonl"
        trajectory_path.parent.mkdir(parents=True)
        trajectory_path.write_text("{not-json\n", encoding="utf-8")

        with pytest.raises(CorruptRecordError, match="trajectory log quarantined"):
            [item async for item in repo.read_trajectories("g", "train")]

        assert not trajectory_path.exists()

    async def test_corrupt_trajectory_reports_quarantine_failure(self, tmp_path: Path) -> None:
        repo = ReadOnlyQuarantineRepository(root=tmp_path)
        trajectory_path = tmp_path / "graphs" / "g" / "trajectories" / "train.jsonl"
        trajectory_path.parent.mkdir(parents=True)
        trajectory_path.write_text("{not-json\n", encoding="utf-8")

        with pytest.raises(CorruptRecordError, match="quarantine failed"):
            [item async for item in repo.read_trajectories("g", "train")]

    async def test_read_trajectories_filtered_by_split(
        self,
        tmp_path: Path,
    ) -> None:
        repo = FilesystemRepository(root=tmp_path)
        await repo.save_graph(StorageSamples.graph("g"))
        await repo.append_trajectory("g", "train", StorageSamples.trajectory("t"))
        await repo.append_trajectory("g", "val", StorageSamples.trajectory("v"))
        train = [t async for t in repo.read_trajectories("g", "train")]
        val = [t async for t in repo.read_trajectories("g", "val")]
        assert len(train) == 1 and train[0].task.query == "t"
        assert len(val) == 1 and val[0].task.query == "v"

    async def test_read_trajectories_missing_split_empty(
        self,
        tmp_path: Path,
    ) -> None:
        repo = FilesystemRepository(root=tmp_path)
        await repo.save_graph(StorageSamples.graph("g"))
        trajectories = [t async for t in repo.read_trajectories("g", "train")]
        assert trajectories == []

    async def test_save_overwrites(self, tmp_path: Path) -> None:
        repo = FilesystemRepository(root=tmp_path)
        await repo.save_graph(StorageSamples.graph("g"))
        new_graph = ProceduralGraph(
            id="g",
            nodes={"answer": Node(id="answer")},
            terminal_ids={"answer"},
        )
        await repo.save_graph(new_graph)
        loaded = await repo.load_graph("g")
        assert "answer" in loaded.nodes
        assert "start" not in loaded.nodes

    async def test_create_rejects_duplicate(self, tmp_path: Path) -> None:
        repo = FilesystemRepository(root=tmp_path)
        await repo.create_graph(StorageSamples.graph("g"))
        with pytest.raises(GraphAlreadyExistsError):
            await repo.create_graph(StorageSamples.graph("g"))

    async def test_compare_and_swap_updates_revision(self, tmp_path: Path) -> None:
        repo = FilesystemRepository(root=tmp_path)
        await repo.save_graph(StorageSamples.graph("g"))
        updated = await repo.save_graph_if_revision(StorageSamples.graph("g"), expected_revision=0)
        assert updated.revision == 1
        with pytest.raises(GraphRevisionConflictError):
            await repo.save_graph_if_revision(StorageSamples.graph("g"), expected_revision=0)

    async def test_concurrent_compare_and_swap_has_one_winner(self, tmp_path: Path) -> None:
        repo = FilesystemRepository(root=tmp_path)
        graph = StorageSamples.graph("concurrent")
        await repo.save_graph(graph)

        outcomes = await asyncio.gather(
            *(
                repo.save_graph_if_revision(
                    graph.model_copy(update={"metadata": {"writer": index}}),
                    expected_revision=0,
                )
                for index in range(8)
            ),
            return_exceptions=True,
        )
        assert sum(isinstance(outcome, ProceduralGraph) for outcome in outcomes) == 1
        assert sum(isinstance(outcome, GraphRevisionConflictError) for outcome in outcomes) == 7
        assert (await repo.load_graph("concurrent")).revision == 1

    async def test_concurrent_restore_and_compare_and_swap_have_one_winner(
        self, tmp_path: Path
    ) -> None:
        repo = FilesystemRepository(root=tmp_path)
        graph = StorageSamples.graph("restore-race")
        await repo.save_graph(graph)
        await repo.snapshot("restore-race", "v0")

        outcomes = await asyncio.gather(
            repo.restore_snapshot("restore-race", "v0", expected_revision=0),
            *(
                repo.save_graph_if_revision(
                    graph.model_copy(update={"metadata": {"writer": index}}),
                    expected_revision=0,
                )
                for index in range(4)
            ),
            return_exceptions=True,
        )
        assert sum(isinstance(outcome, ProceduralGraph) for outcome in outcomes) == 1
        assert sum(isinstance(outcome, GraphRevisionConflictError) for outcome in outcomes) == 4
        assert (await repo.load_graph("restore-race")).revision == 1

    async def test_concurrent_saves_advance_the_revision_once_each(self, tmp_path: Path) -> None:
        repo = FilesystemRepository(root=tmp_path)
        await repo.save_graph(StorageSamples.graph("save-race"))
        await asyncio.gather(
            *(repo.save_graph(StorageSamples.graph("save-race")) for _ in range(5))
        )
        assert (await repo.load_graph("save-race")).revision == 5

    async def test_lifecycle_methods_are_no_ops(self, tmp_path: Path) -> None:
        repo = FilesystemRepository(root=tmp_path)
        await repo.initialize()
        await repo.close()
        assert tmp_path.is_dir()

    async def test_restore_missing_snapshot_raises(self, tmp_path: Path) -> None:
        repo = FilesystemRepository(root=tmp_path)
        await repo.save_graph(StorageSamples.graph("g"))
        with pytest.raises(FileNotFoundError, match="snapshot 'v1' not found"):
            await repo.restore_snapshot("g", "v1")

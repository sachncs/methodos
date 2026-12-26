"""JSON-file graph store for development and CI.

Layout under the repository root:

    graphs/<graph_id>/graph.json                  current retained graph
    graphs/<graph_id>/trajectories/<split>.jsonl  appended trajectories
    graphs/<graph_id>/snapshots/<tag>.json        tagged snapshots
    graphs/<graph_id>/evolution-events.jsonl      evolution decisions
    graphs/<graph_id>/corrupt/                    quarantined corrupt records

Graph files are written atomically through a temporary file and `os.replace`.
Compare-and-swap updates are serialized by an in-process lock per graph, so
this backend is safe for one process only.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import ClassVar, NoReturn

import aiofiles
import structlog

from methodos.domain.schema import ProceduralGraph
from methodos.storage.contracts import (
    CorruptRecordError,
    EvolutionEvent,
    GraphAlreadyExistsError,
    GraphRevisionConflictError,
    StorageComponent,
    Trajectory,
)
from methodos.storage.tracing import StorageTracer

__all__ = [
    "FilesystemRepository",
]

logger = structlog.get_logger(__name__)


class FilesystemRepository:
    """`Repository` that stores graphs and logs as JSON files.

    Attributes:
        root: Directory under which `graphs/<id>/...` is stored.
        graph_locks: In-process compare-and-swap lock per graph id.
        tracer: Opens a span around every graph operation.
    """

    tracer: ClassVar[StorageTracer] = StorageTracer("filesystem")

    def __init__(self, *, root: Path) -> None:
        """Create the root directory if needed.

        Args:
            root: Filesystem root under which `graphs/<id>/...` is stored.
        """
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.graph_locks: dict[str, asyncio.Lock] = {}

    async def initialize(self) -> None:
        """Do nothing: the root directory is created on construction."""

    async def close(self) -> None:
        """Do nothing: the filesystem backend holds no open resources."""

    def graph_lock(self, graph_id: str) -> asyncio.Lock:
        """Return the in-process compare-and-swap lock for one graph.

        Args:
            graph_id: Identifier of the graph.

        Returns:
            The lock, created on first use.
        """
        if graph_id not in self.graph_locks:
            self.graph_locks[graph_id] = asyncio.Lock()
        return self.graph_locks[graph_id]

    def graph_dir(self, graph_id: str) -> Path:
        """Return the directory where artifacts for `graph_id` are stored.

        Args:
            graph_id: Identifier of the graph; validated as a path component.

        Returns:
            The graph directory.

        Raises:
            ValueError: If `graph_id` is not a safe storage name.
        """
        return self.root / "graphs" / StorageComponent.validate(graph_id, field="graph_id")

    def quarantine(self, path: Path) -> Path:
        """Move a corrupt record aside without deleting the evidence.

        Args:
            path: The corrupt file.

        Returns:
            The file's new path under the sibling `corrupt/` directory.

        Raises:
            OSError: If the file cannot be moved.
        """
        quarantine_dir = path.parent / "corrupt"
        quarantine_dir.mkdir(parents=True, exist_ok=True)
        destination = quarantine_dir / f"{path.name}.{time.time_ns()}.corrupt"
        os.replace(path, destination)
        logger.warning(
            "corrupt_record_quarantined",
            backend="filesystem",
            path=str(path),
            destination=str(destination),
        )
        return destination

    def raise_corrupt(
        self, path: Path, *, failure: str, success: str, cause: Exception
    ) -> NoReturn:
        """Quarantine a corrupt file and raise the error that reports it.

        Args:
            path: The corrupt file.
            failure: Message used when the quarantine itself fails.
            success: Message prefix completed with the quarantine path.
            cause: The decoding error that revealed the corruption.

        Raises:
            CorruptRecordError: Always; chained to the quarantine failure when
                the file cannot be moved, otherwise to `cause`.
        """
        try:
            quarantined = self.quarantine(path)
        except OSError as quarantine_exc:
            raise CorruptRecordError(failure) from quarantine_exc
        raise CorruptRecordError(f"{success} {quarantined}") from cause

    async def load_graph(self, graph_id: str) -> ProceduralGraph:
        """Load and return the graph identified by `graph_id`.

        Args:
            graph_id: Identifier of the graph.

        Returns:
            The stored graph.

        Raises:
            FileNotFoundError: If `graph.json` does not exist for `graph_id`.
            CorruptRecordError: If the file is not a valid graph; it is quarantined.
        """
        with self.tracer.span("load_graph", graph_id=graph_id):
            path = self.graph_dir(graph_id) / "graph.json"
            if not path.exists():
                raise FileNotFoundError(f"graph {graph_id!r} not found at {path}")
            try:
                async with aiofiles.open(path, encoding="utf-8") as f:
                    data = json.loads(await f.read())
                return ProceduralGraph.model_validate(data)
            except (ValueError, TypeError) as exc:
                self.raise_corrupt(
                    path,
                    failure=f"corrupt graph {graph_id!r}; quarantine failed",
                    success=f"corrupt graph {graph_id!r} quarantined at",
                    cause=exc,
                )

    async def write_graph_file(self, graph_dir: Path, graph: ProceduralGraph) -> Path:
        """Atomically replace `graph.json` in `graph_dir` with `graph`.

        Args:
            graph_dir: Existing directory of the graph.
            graph: Graph to write.

        Returns:
            Path of the written `graph.json`.
        """
        target = graph_dir / "graph.json"
        fd, tmp_path_str = tempfile.mkstemp(
            prefix="graph_",
            suffix=".json.tmp",
            dir=str(graph_dir),
        )
        tmp_path = Path(tmp_path_str)
        try:
            async with aiofiles.open(tmp_path, "w", encoding="utf-8") as f:
                await f.write(graph.model_dump_json(indent=2))
                await f.flush()
            os.replace(tmp_path, target)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
            os.close(fd)
        return target

    async def save_graph(self, graph: ProceduralGraph) -> None:
        """Persist `graph` atomically, advancing the stored revision.

        Args:
            graph: Graph to store; its `revision` is updated in place.
        """
        with self.tracer.span("save_graph", graph_id=graph.id):
            async with self.graph_lock(graph.id):
                await self.replace_graph(graph)

    async def replace_graph(self, graph: ProceduralGraph) -> None:
        """Write `graph` over the stored one, advancing the revision.

        The caller must hold `graph_lock(graph.id)`, so the revision read and
        the write cannot interleave with another writer in this process.

        Args:
            graph: Graph to store; its `revision` is updated in place.
        """
        graph_dir = self.graph_dir(graph.id)
        graph_dir.mkdir(parents=True, exist_ok=True)
        if (graph_dir / "graph.json").exists():
            existing = await self.load_graph(graph.id)
            graph.revision = existing.revision + 1
        target = await self.write_graph_file(graph_dir, graph)
        logger.info(
            "graph_saved",
            backend="filesystem",
            graph_id=graph.id,
            revision=graph.revision,
            path=str(target),
        )

    async def create_graph(self, graph: ProceduralGraph) -> None:
        """Create a graph atomically without replacing an existing graph.

        Args:
            graph: Graph to create.

        Raises:
            GraphAlreadyExistsError: If the graph directory already exists.
        """
        with self.tracer.span("create_graph", graph_id=graph.id):
            graph_dir = self.graph_dir(graph.id)
            graph_dir.parent.mkdir(parents=True, exist_ok=True)
            try:
                graph_dir.mkdir()
            except FileExistsError as exc:
                raise GraphAlreadyExistsError(f"graph {graph.id!r} already exists") from exc
            await self.write_graph_file(graph_dir, graph)
            logger.info(
                "graph_created", backend="filesystem", graph_id=graph.id, revision=graph.revision
            )

    async def save_graph_if_revision(
        self, graph: ProceduralGraph, expected_revision: int
    ) -> ProceduralGraph:
        """Save a graph when its on-disk revision still matches.

        Args:
            graph: Replacement graph.
            expected_revision: Revision the caller last read.

        Returns:
            The saved graph with its new revision.

        Raises:
            FileNotFoundError: If the graph does not exist.
            GraphRevisionConflictError: If the stored revision differs.
        """
        with self.tracer.span("save_graph_if_revision", graph_id=graph.id):
            async with self.graph_lock(graph.id):
                existing = await self.load_graph(graph.id)
                if existing.revision != expected_revision:
                    raise GraphRevisionConflictError.detected(
                        backend="filesystem",
                        graph_id=graph.id,
                        expected_revision=expected_revision,
                        current_revision=existing.revision,
                    )
                updated = graph.model_copy(update={"revision": existing.revision + 1})
                await self.replace_graph(updated)
                return updated

    async def snapshot(self, graph_id: str, tag: str) -> None:
        """Persist a tagged snapshot of `graph_id`'s current state.

        Args:
            graph_id: Identifier of the graph.
            tag: Snapshot name.
        """
        await self.write_snapshot(graph_id, tag, expected_revision=None)

    async def snapshot_if_revision(
        self,
        graph_id: str,
        tag: str,
        *,
        expected_revision: int,
    ) -> None:
        """Persist a snapshot only when the current revision matches.

        Args:
            graph_id: Identifier of the graph.
            tag: Snapshot name.
            expected_revision: Revision the caller last read.
        """
        await self.write_snapshot(graph_id, tag, expected_revision=expected_revision)

    async def write_snapshot(
        self,
        graph_id: str,
        tag: str,
        *,
        expected_revision: int | None,
    ) -> None:
        """Write one snapshot while holding the graph's lock.

        Args:
            graph_id: Identifier of the graph.
            tag: Snapshot name; validated as a path component.
            expected_revision: Required current revision, or `None` for any.

        Raises:
            ValueError: If `tag` is not a safe storage name.
            FileNotFoundError: If the graph does not exist.
            GraphRevisionConflictError: If the current revision differs.
        """
        with self.tracer.span("write_snapshot", graph_id=graph_id):
            StorageComponent.validate(tag, field="tag")
            async with self.graph_lock(graph_id):
                graph = await self.load_graph(graph_id)
                if expected_revision is not None and graph.revision != expected_revision:
                    raise GraphRevisionConflictError.detected(
                        backend="filesystem",
                        graph_id=graph_id,
                        expected_revision=expected_revision,
                        current_revision=graph.revision,
                    )
                snap_dir = self.graph_dir(graph_id) / "snapshots"
                snap_dir.mkdir(parents=True, exist_ok=True)
                dest = snap_dir / f"{tag}.json"
                async with aiofiles.open(dest, "wb") as f:
                    await f.write(graph.model_dump_json(indent=2).encode())
            logger.info(
                "graph_snapshotted",
                backend="filesystem",
                graph_id=graph_id,
                tag=tag,
                revision=graph.revision,
            )

    async def restore_snapshot(
        self,
        graph_id: str,
        tag: str,
        *,
        expected_revision: int | None = None,
    ) -> ProceduralGraph:
        """Restore a tagged snapshot while advancing the graph revision.

        Args:
            graph_id: Identifier of the graph.
            tag: Snapshot name.
            expected_revision: Revision the caller last read, if guarded.

        Returns:
            The restored graph with its new revision.

        Raises:
            ValueError: If `tag` is not a safe storage name.
            FileNotFoundError: If the graph or snapshot does not exist.
            GraphRevisionConflictError: If the current revision differs.
        """
        with self.tracer.span("restore_snapshot", graph_id=graph_id):
            StorageComponent.validate(tag, field="tag")
            async with self.graph_lock(graph_id):
                current = await self.load_graph(graph_id)
                if expected_revision is not None and current.revision != expected_revision:
                    raise GraphRevisionConflictError.detected(
                        backend="filesystem",
                        graph_id=graph_id,
                        expected_revision=expected_revision,
                        current_revision=current.revision,
                    )
                path = self.graph_dir(graph_id) / "snapshots" / f"{tag}.json"
                if not path.exists():
                    raise FileNotFoundError(f"snapshot {tag!r} not found for graph {graph_id!r}")
                async with aiofiles.open(path, encoding="utf-8") as f:
                    snapshot = ProceduralGraph.model_validate_json(await f.read())
                restored = snapshot.model_copy(update={"id": graph_id})
                await self.replace_graph(restored)
                stored = await self.load_graph(graph_id)
            logger.info(
                "graph_restored",
                backend="filesystem",
                graph_id=graph_id,
                tag=tag,
                revision=stored.revision,
            )
            return stored

    async def append_trajectory(self, graph_id: str, split: str, trajectory: Trajectory) -> None:
        """Append `trajectory` to `graph_id`'s `split` log.

        Args:
            graph_id: Identifier of the graph.
            split: Trajectory split; validated as a path component.
            trajectory: Trajectory to append.

        Raises:
            ValueError: If `split` is not a safe storage name.
        """
        with self.tracer.span("append_trajectory", graph_id=graph_id):
            StorageComponent.validate(split, field="split")
            traj_dir = self.graph_dir(graph_id) / "trajectories"
            traj_dir.mkdir(parents=True, exist_ok=True)
            path = traj_dir / f"{split}.jsonl"
            async with aiofiles.open(path, "a", encoding="utf-8") as f:
                await f.write(trajectory.to_json() + "\n")
            logger.debug(
                "trajectory_appended", backend="filesystem", graph_id=graph_id, split=split
            )

    async def read_trajectories(self, graph_id: str, split: str) -> AsyncIterator[Trajectory]:
        """Yield trajectories for `graph_id` from `split`, oldest first.

        Args:
            graph_id: Identifier of the graph.
            split: Trajectory split; validated as a path component.

        Yields:
            Each stored trajectory.

        Raises:
            ValueError: If `split` is not a safe storage name.
            CorruptRecordError: If a line cannot be decoded; the log is quarantined.
        """
        StorageComponent.validate(split, field="split")
        path = self.graph_dir(graph_id) / "trajectories" / f"{split}.jsonl"
        if not path.exists():
            return
        async with aiofiles.open(path, encoding="utf-8") as f:
            async for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    trajectory = Trajectory.from_json(stripped)
                except (ValueError, TypeError, KeyError, IndexError) as exc:
                    self.raise_corrupt(
                        path,
                        failure=f"corrupt trajectory log for {graph_id!r}; quarantine failed",
                        success="corrupt trajectory log quarantined at",
                        cause=exc,
                    )
                yield trajectory

    async def append_evolution_event(self, event: EvolutionEvent) -> None:
        """Append an immutable evolution decision to a JSONL audit log.

        Args:
            event: Decision to record.
        """
        with self.tracer.span("append_evolution_event", graph_id=event.graph_id):
            path = self.graph_dir(event.graph_id) / "evolution-events.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "round_index": event.round_index,
                "outcome": event.outcome,
                "current_score": event.current_score,
                "candidate_score": event.candidate_score,
                "edit_count": event.edit_count,
                "created_at": event.created_at,
            }
            async with aiofiles.open(path, "a", encoding="utf-8") as f:
                await f.write(json.dumps(record) + "\n")
            logger.debug(
                "evolution_event_appended",
                backend="filesystem",
                graph_id=event.graph_id,
                round_index=event.round_index,
                outcome=event.outcome,
            )

    async def read_evolution_events(self, graph_id: str) -> AsyncIterator[EvolutionEvent]:
        """Yield evolution decisions for `graph_id`, oldest first.

        Args:
            graph_id: Identifier of the graph.

        Yields:
            Each recorded decision.
        """
        path = self.graph_dir(graph_id) / "evolution-events.jsonl"
        if not path.exists():
            return
        async with aiofiles.open(path, encoding="utf-8") as f:
            async for line in f:
                if not line.strip():
                    continue
                yield EvolutionEvent(graph_id=graph_id, **json.loads(line))

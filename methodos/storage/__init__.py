"""Persistence layer for `methodos`.

- `contracts`: persisted records (`Task`, `Trajectory`, `EvolutionEvent`,
  `ScoredMatch`), storage errors, `StorageComponent` name validation and the
  capability protocols `Repository`, `RateLimiter` and `BackupStore`.
- `filesystem`: `FilesystemRepository`, JSON files for development and CI.
- `sqlite`: `SQLiteRepository`, the single-host production default.
- `postgres`: `PostgresRepository`, pooled storage for scaled-out services.
- `vector`: `VectorIndex`, `SilentVectorIndex` and `SqliteVecIndex`.
- `settings`: `StorageSettings`, which selects a backend from `PGRAPH_*`
  environment variables.
- `backends`: shared SQLite and Postgres connection plumbing.
"""

from __future__ import annotations

from methodos.storage.contracts import (
    BackupStore,
    CorruptRecordError,
    EvolutionEvent,
    GraphAlreadyExistsError,
    GraphRevisionConflictError,
    RateLimiter,
    Repository,
    ScoredMatch,
    StorageComponent,
    Task,
    Trajectory,
)
from methodos.storage.filesystem import FilesystemRepository
from methodos.storage.postgres import PostgresRepository
from methodos.storage.settings import StorageSettings
from methodos.storage.sqlite import SQLiteRepository
from methodos.storage.vector import SilentVectorIndex, SqliteVecIndex, VectorIndex

__all__ = [
    "BackupStore",
    "CorruptRecordError",
    "EvolutionEvent",
    "FilesystemRepository",
    "GraphAlreadyExistsError",
    "GraphRevisionConflictError",
    "PostgresRepository",
    "RateLimiter",
    "Repository",
    "SQLiteRepository",
    "ScoredMatch",
    "SilentVectorIndex",
    "SqliteVecIndex",
    "StorageComponent",
    "StorageSettings",
    "Task",
    "Trajectory",
    "VectorIndex",
]

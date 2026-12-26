"""Persistence layer for `methodos`.

This module provides:
- `Repository` Protocol: async interface for graph + trajectory storage.
- `VectorIndex` Protocol: sync interface for semantic search.
- `ScoredMatch`, `Task`, `Trajectory`: data classes used by both this
  module and `methodos.evolution`.
- `SilentVectorIndex`: default VectorIndex; satisfies the Protocol with no
  side effects. Production deployments opt into `SqliteVecIndex`.
- `FilesystemRepository`: JSON-based persistence for development.
- `SQLiteRepository`: production default with WAL + FK + indices.
- `PostgresRepository`: optional pooled backend for horizontally scaled service deployments.
- `SqliteVecIndex`: sqlite-vec integration for semantic search.
- `build_repository()`: env-driven factory selecting backend.

Engineering notes:
- Public repository configuration is documented; implementation-only state
  follows the one-leading-underscore convention.
- No lazy imports; `sqlite3`, `aiosqlite`, `aiofiles`, `sqlite_vec` are
  all top-level.
- SQLite schema is idempotent and uses FK + WAL for safety.
- `Task` and `Trajectory` live here (not in `evolution`) because they
  are persistence shapes; `evolution` imports them.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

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
from methodos.storage.sqlite import SQLiteRepository
from methodos.storage.vector import SilentVectorIndex, SqliteVecIndex, VectorIndex

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------
# Factory
# ----------------------------------------------------------------------------


def build_repository() -> Repository:
    """Construct the configured Repository from environment variables.

    Env vars:
        PGRAPH_BACKEND: "sqlite" (default), "filesystem", or "postgres"
        PGRAPH_HOME: data root (default: ~/.methodos)
        PGRAPH_POSTGRES_DSN: asyncpg DSN when PGRAPH_BACKEND=postgres
        PGRAPH_VEC: "1" to enable sqlite-vec (default: disabled)
        PGRAPH_VEC_DIM: embedding dimension when PGRAPH_VEC=1 (default: 1536)
    """
    backend = os.environ.get("PGRAPH_BACKEND", "sqlite").lower()
    home = Path(os.environ.get("PGRAPH_HOME", Path.home() / ".methodos")).expanduser()
    home.mkdir(parents=True, exist_ok=True)

    if backend == "filesystem":
        return FilesystemRepository(root=home)

    if backend == "sqlite":
        db_path = home / "methodos.db"
        vector_index: VectorIndex = SilentVectorIndex()
        if os.environ.get("PGRAPH_VEC") == "1":
            dim = int(os.environ.get("PGRAPH_VEC_DIM", "1536"))
            vector_index = SqliteVecIndex(db_path=db_path, dim=dim)
        return SQLiteRepository(db_path=db_path, vector_index=vector_index)

    if backend == "postgres":
        dsn = os.environ.get("PGRAPH_POSTGRES_DSN", "").strip()
        if not dsn:
            raise ValueError("PGRAPH_POSTGRES_DSN is required when PGRAPH_BACKEND=postgres")
        return PostgresRepository(dsn=dsn)

    raise ValueError(f"unknown PGRAPH_BACKEND: {backend!r}")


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
    "Task",
    "Trajectory",
    "VectorIndex",
    "build_repository",
]

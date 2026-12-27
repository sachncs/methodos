"""Semantic-search indexes for graph nodes.

- `VectorIndex`: the synchronous capability protocol.
- `SilentVectorIndex`: the default index; stores nothing and finds nothing.
- `SqliteVecIndex`: cosine search in a sqlite-vec `vec0` table, enabled with
  `PGRAPH_VEC=1` and sharing the SQLite repository's database file.

`methodos` itself never writes to or queries the index: node matching is exact
(`ActionMatcher`). The index is a storage capability for hosts that embed node
descriptions themselves.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import structlog

from methodos.storage.backends import SQLITE_VEC, SqliteDatabase
from methodos.storage.contracts import ScoredMatch

__all__ = [
    "SilentVectorIndex",
    "SqliteVecIndex",
    "VectorIndex",
]

logger = structlog.get_logger(__name__)


@runtime_checkable
class VectorIndex(Protocol):
    """Synchronous semantic-search capability."""

    def upsert(self, key: str, vector: list[float]) -> None:
        """Store `vector` under `key`, replacing any existing entry.

        Args:
            key: Unique identifier for the vector.
            vector: Embedding values.
        """
        ...

    def query(self, vector: list[float], k: int) -> list[ScoredMatch]:
        """Return up to `k` matches nearest to `vector` by cosine distance.

        Args:
            vector: Query embedding.
            k: Maximum number of matches.

        Returns:
            Matches sorted by similarity, highest first.
        """
        ...


class SilentVectorIndex:
    """Default `VectorIndex` with zero side effects."""

    def upsert(self, key: str, vector: list[float]) -> None:
        """Discard the vector.

        Args:
            key: Ignored.
            vector: Ignored.
        """

    def query(self, vector: list[float], k: int) -> list[ScoredMatch]:
        """Return no matches.

        Args:
            vector: Ignored.
            k: Ignored.

        Returns:
            An empty list.
        """
        return []


class SqliteVecIndex:
    """`VectorIndex` backed by a sqlite-vec `vec0` virtual table.

    The database file can be shared with `SQLiteRepository`, so one file holds
    both relational and vector data.

    Attributes:
        db_path: SQLite file path.
        dim: Embedding dimensionality.
        database: Connection factory that loads the sqlite-vec extension.
        vec: The loaded `sqlite_vec` module, used to pack vectors.
    """

    def __init__(self, *, db_path: Path, dim: int) -> None:
        """Validate the dimension and create the vector table if needed.

        Args:
            db_path: SQLite file path (shared with `SQLiteRepository`).
            dim: Embedding dimensionality; must be positive.

        Raises:
            ValueError: If `dim` is not positive.
            RuntimeError: If sqlite-vec is not installed.
        """
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        self.vec = SQLITE_VEC.load()
        self.db_path = Path(db_path)
        self.dim = dim
        self.database = SqliteDatabase(self.db_path, extension=SQLITE_VEC)
        self.ensure_table()

    def ensure_table(self) -> None:
        """Create the `vec_nodes` virtual table if it does not exist."""
        with self.database.connect() as connection:
            connection.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_nodes "
                f"USING vec0(key TEXT PRIMARY KEY, embedding float[{self.dim}])"
            )

    def upsert(self, key: str, vector: list[float]) -> None:
        """Store a vector under `key`, replacing any existing entry.

        Args:
            key: Unique identifier for the vector.
            vector: Embedding values; must have length equal to `dim`.

        Raises:
            ValueError: If `len(vector) != dim`.
        """
        if len(vector) != self.dim:
            raise ValueError(f"vector length {len(vector)} != dim {self.dim}")
        packed = self.vec.serialize_float32(vector)
        with self.database.connect() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO vec_nodes (key, embedding) VALUES (?, ?)",
                (key, packed),
            )
        logger.debug("vector_upserted", key=key, dim=self.dim)

    def query(self, vector: list[float], k: int) -> list[ScoredMatch]:
        """Return up to `k` vectors nearest to `vector` by cosine distance.

        Args:
            vector: Query embedding; must have length equal to `dim`.
            k: Maximum number of matches to return.

        Returns:
            Matches sorted by similarity (highest first). Empty when `k <= 0`
            or the index is empty.

        Raises:
            ValueError: If `len(vector) != dim`.
        """
        if len(vector) != self.dim:
            raise ValueError(f"vector length {len(vector)} != dim {self.dim}")
        if k <= 0:
            return []
        packed = self.vec.serialize_float32(vector)
        with self.database.connect() as connection:
            rows = connection.execute(
                "SELECT key, distance FROM vec_nodes "
                "WHERE embedding MATCH ? ORDER BY distance LIMIT ?",
                (packed, k),
            ).fetchall()
        return [ScoredMatch(key=row["key"], score=1.0 - row["distance"]) for row in rows]

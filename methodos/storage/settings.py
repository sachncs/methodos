"""Environment-driven selection of the graph-store backend.

`StorageSettings.from_env()` reads:

- `PGRAPH_BACKEND`: `sqlite` (default), `filesystem` or `postgres`.
- `PGRAPH_HOME`: data root (default `~/.methodos`).
- `PGRAPH_POSTGRES_DSN`: asyncpg DSN, required when the backend is `postgres`.
- `PGRAPH_VEC`: `1` enables the sqlite-vec index for the SQLite backend.
- `PGRAPH_VEC_DIM`: embedding dimension when `PGRAPH_VEC=1` (default 1536).

`StorageSettings.open()` builds the configured `Repository`.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import structlog

from methodos.storage.contracts import Repository
from methodos.storage.filesystem import FilesystemRepository
from methodos.storage.postgres import PostgresRepository
from methodos.storage.sqlite import SQLiteRepository
from methodos.storage.vector import SilentVectorIndex, SqliteVecIndex, VectorIndex

__all__ = [
    "StorageSettings",
]

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class StorageSettings:
    """Validated-on-open graph-store configuration.

    Attributes:
        backend: Lower-cased backend name.
        home: Data root; created when the repository is opened.
        postgres_dsn: Stripped asyncpg DSN, or empty when not configured.
        vector_dim: Embedding dimension of the sqlite-vec index, or `None`
            when vector search is disabled.
        DEFAULT_VECTOR_DIM: Dimension used when `PGRAPH_VEC_DIM` is unset.
    """

    backend: str
    home: Path
    postgres_dsn: str = ""
    vector_dim: int | None = None

    DEFAULT_VECTOR_DIM: ClassVar[int] = 1536

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> StorageSettings:
        """Read the settings from environment variables.

        Args:
            environ: Variables to read; defaults to `os.environ`.

        Returns:
            The settings; nothing is validated until `open()`.

        Raises:
            ValueError: If SQLite vector search is enabled and `PGRAPH_VEC_DIM`
                is not a positive integer.
        """
        env = os.environ if environ is None else environ
        backend = env.get("PGRAPH_BACKEND", "sqlite").lower()
        vector_dim: int | None = None
        if backend == "sqlite" and env.get("PGRAPH_VEC", "").strip() == "1":
            vector_dim = cls.vector_dimension(env.get("PGRAPH_VEC_DIM", ""))
        return cls(
            backend=backend,
            home=Path(env.get("PGRAPH_HOME", str(Path.home() / ".methodos"))).expanduser(),
            postgres_dsn=env.get("PGRAPH_POSTGRES_DSN", "").strip(),
            vector_dim=vector_dim,
        )

    def openers(self) -> Mapping[str, Callable[[], Repository]]:
        """Return the repository constructor for each supported backend.

        Returns:
            Backend name to zero-argument constructor.
        """
        return {
            "filesystem": self.open_filesystem,
            "sqlite": self.open_sqlite,
            "postgres": self.open_postgres,
        }

    @classmethod
    def vector_dimension(cls, raw: str) -> int:
        """Parse `PGRAPH_VEC_DIM`, using the default when it is blank.

        Args:
            raw: The variable's value, possibly blank or padded.

        Returns:
            The embedding dimension.

        Raises:
            ValueError: If the value is not a positive integer; the message
                names the variable.
        """
        text = raw.strip()
        if not text:
            return cls.DEFAULT_VECTOR_DIM
        try:
            dimension = int(text)
        except ValueError as exc:
            raise ValueError(f"PGRAPH_VEC_DIM must be a positive integer, got {raw!r}") from exc
        if dimension <= 0:
            raise ValueError(f"PGRAPH_VEC_DIM must be a positive integer, got {raw!r}")
        return dimension

    def open(self) -> Repository:
        """Create the data root and construct the configured repository.

        Returns:
            The repository; Postgres connects lazily on first use.

        Raises:
            ValueError: If the backend is unknown or Postgres has no DSN.
        """
        self.home.mkdir(parents=True, exist_ok=True)
        opener = self.openers().get(self.backend)
        if opener is None:
            raise ValueError(f"unknown PGRAPH_BACKEND: {self.backend!r}")
        repository = opener()
        logger.debug("storage_opened", backend=self.backend, home=str(self.home))
        return repository

    def open_filesystem(self) -> FilesystemRepository:
        """Construct the JSON-file repository under `home`.

        Returns:
            The filesystem repository.
        """
        return FilesystemRepository(root=self.home)

    def open_sqlite(self) -> SQLiteRepository:
        """Construct the SQLite repository at `home/methodos.db`.

        Returns:
            The SQLite repository, with a sqlite-vec index when enabled.
        """
        db_path = self.home / "methodos.db"
        vector_index: VectorIndex = SilentVectorIndex()
        if self.vector_dim is not None:
            vector_index = SqliteVecIndex(db_path=db_path, dim=self.vector_dim)
        return SQLiteRepository(db_path=db_path, vector_index=vector_index)

    def open_postgres(self) -> PostgresRepository:
        """Construct the pooled Postgres repository without connecting.

        Returns:
            The Postgres repository.

        Raises:
            ValueError: If `postgres_dsn` is empty.
        """
        if not self.postgres_dsn:
            raise ValueError("PGRAPH_POSTGRES_DSN is required when PGRAPH_BACKEND=postgres")
        return PostgresRepository(dsn=self.postgres_dsn)

"""Tests for `methodos.storage.settings`."""

from __future__ import annotations

from pathlib import Path

import pytest

from methodos.storage import (
    FilesystemRepository,
    PostgresRepository,
    SQLiteRepository,
    SqliteVecIndex,
    StorageSettings,
)
from methodos.storage.backends import SQLITE_VEC


class TestStorageSettings:
    """`StorageSettings` selects the backend from env vars."""

    def test_default_returns_sqlite(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setenv("PGRAPH_HOME", str(tmp_path))
        monkeypatch.delenv("PGRAPH_BACKEND", raising=False)
        repo = StorageSettings.from_env().open()
        assert isinstance(repo, SQLiteRepository)

    def test_filesystem_backend(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setenv("PGRAPH_HOME", str(tmp_path))
        monkeypatch.setenv("PGRAPH_BACKEND", "filesystem")
        repo = StorageSettings.from_env().open()
        assert isinstance(repo, FilesystemRepository)

    def test_unknown_backend_raises(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setenv("PGRAPH_HOME", str(tmp_path))
        monkeypatch.setenv("PGRAPH_BACKEND", "bogus")
        with pytest.raises(ValueError, match="unknown PGRAPH_BACKEND"):
            StorageSettings.from_env().open()

    def test_postgres_backend_requires_dsn(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("PGRAPH_HOME", str(tmp_path))
        monkeypatch.setenv("PGRAPH_BACKEND", "postgres")
        monkeypatch.delenv("PGRAPH_POSTGRES_DSN", raising=False)
        with pytest.raises(ValueError, match="PGRAPH_POSTGRES_DSN is required"):
            StorageSettings.from_env().open()

    def test_postgres_backend_constructs_without_connecting(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("PGRAPH_HOME", str(tmp_path))
        monkeypatch.setenv("PGRAPH_BACKEND", "postgres")
        monkeypatch.setenv("PGRAPH_POSTGRES_DSN", "postgresql://localhost/db")
        repo = StorageSettings.from_env().open()
        assert isinstance(repo, PostgresRepository)

    def test_from_env_reads_explicit_mapping(self, tmp_path: Path) -> None:
        settings = StorageSettings.from_env(
            {
                "PGRAPH_BACKEND": "SQLite",
                "PGRAPH_HOME": str(tmp_path),
                "PGRAPH_POSTGRES_DSN": " postgresql://x ",
                "PGRAPH_VEC": "1",
                "PGRAPH_VEC_DIM": "8",
            }
        )
        assert settings == StorageSettings(
            backend="sqlite", home=tmp_path, postgres_dsn="postgresql://x", vector_dim=8
        )

    def test_vector_dim_is_ignored_unless_sqlite_vectors_are_enabled(self, tmp_path: Path) -> None:
        settings = StorageSettings.from_env(
            {"PGRAPH_BACKEND": "filesystem", "PGRAPH_VEC": "1", "PGRAPH_VEC_DIM": "bad"}
        )
        assert settings.vector_dim is None
        assert StorageSettings.from_env({"PGRAPH_VEC_DIM": "bad"}).vector_dim is None

    @pytest.mark.parametrize("raw", ["bad", "0", "-4", "1.5"])
    def test_invalid_vector_dim_names_the_variable(self, raw: str) -> None:
        with pytest.raises(ValueError, match="PGRAPH_VEC_DIM must be a positive integer"):
            StorageSettings.from_env({"PGRAPH_VEC": "1", "PGRAPH_VEC_DIM": raw})

    def test_blank_vector_dim_uses_the_default_and_flag_tolerates_padding(self) -> None:
        settings = StorageSettings.from_env({"PGRAPH_VEC": " 1 ", "PGRAPH_VEC_DIM": "  "})
        assert settings.vector_dim == StorageSettings.DEFAULT_VECTOR_DIM

    def test_sqlite_vector_index_is_opened_when_enabled(self, tmp_path: Path) -> None:
        if not SQLITE_VEC.available():
            pytest.skip("sqlite-vec is not installed")
        repo = StorageSettings(backend="sqlite", home=tmp_path, vector_dim=4).open()
        assert isinstance(repo, SQLiteRepository)
        assert isinstance(repo.vector_index, SqliteVecIndex)
        assert repo.vector_index.dim == 4

    def test_postgres_repository_validates_configuration(self) -> None:
        with pytest.raises(ValueError, match="dsn must not be empty"):
            PostgresRepository(dsn=" ")
        with pytest.raises(ValueError, match="pool sizes"):
            PostgresRepository(dsn="postgresql://localhost/db", min_size=0)

"""Tests for `methodos.storage.vector`."""

from __future__ import annotations

from pathlib import Path

import pytest

from methodos.storage import SilentVectorIndex, SqliteVecIndex, VectorIndex
from methodos.storage.backends import SQLITE_VEC


class TestVectorIndexProtocol:
    """`VectorIndex` is runtime-checkable."""

    def test_silent_satisfies_protocol(self) -> None:
        assert isinstance(SilentVectorIndex(), VectorIndex)


class TestSilentVectorIndex:
    def test_upsert_is_silent(self) -> None:
        idx = SilentVectorIndex()
        idx.upsert("k", [0.1, 0.2, 0.3])  # no error

    def test_query_returns_empty(self) -> None:
        idx = SilentVectorIndex()
        assert idx.query([0.1, 0.2], 5) == []


class TestSqliteVecIndexValidation:
    """SqliteVecIndex argument validation that needs no extension."""

    def test_requires_positive_dim(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="dim must be positive"):
            SqliteVecIndex(db_path=tmp_path / "vec.db", dim=0)


@pytest.mark.skipif(
    not SQLITE_VEC.available(),
    reason="sqlite-vec is not installed (install methodos[vec])",
)
class TestSqliteVecIndexIfAvailable:
    """SqliteVecIndex: round-trip upsert + cosine query."""

    def test_upsert_validates_dim(self, tmp_path: Path) -> None:
        idx = SqliteVecIndex(db_path=tmp_path / "vec.db", dim=4)
        with pytest.raises(ValueError, match="vector length 3 != dim 4"):
            idx.upsert("k", [0.1, 0.2, 0.3])

    def test_query_validates_dim(self, tmp_path: Path) -> None:
        idx = SqliteVecIndex(db_path=tmp_path / "vec.db", dim=4)
        with pytest.raises(ValueError, match="vector length 2 != dim 4"):
            idx.query([0.1, 0.2], k=1)

    def test_query_with_k_zero_returns_empty(self, tmp_path: Path) -> None:
        idx = SqliteVecIndex(db_path=tmp_path / "vec.db", dim=4)
        assert idx.query([0.1, 0.2, 0.3, 0.4], k=0) == []

    def test_upsert_and_query_round_trip(self, tmp_path: Path) -> None:
        idx = SqliteVecIndex(db_path=tmp_path / "vec.db", dim=4)
        idx.upsert("a", [1.0, 0.0, 0.0, 0.0])
        idx.upsert("b", [0.0, 1.0, 0.0, 0.0])
        # Query for vector closest to "a".
        matches = idx.query([1.0, 0.0, 0.0, 0.0], k=1)
        assert len(matches) == 1
        assert matches[0].key == "a"
        assert matches[0].score > 0.99  # cosine ~1 for identical vectors

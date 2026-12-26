"""Tests for release provenance verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar

import pytest

from scripts.verify_release_manifest import ReleaseManifestError, ReleaseManifestVerifier


class TestReleaseManifestVerifier:
    MANIFEST: ClassVar[dict[str, str]] = {
        "package_version": "0.1.0",
        "source_revision": "0123456789abcdef0123456789abcdef01234567",
        "image": "ghcr.io/sachncs/methodos@sha256:" + "a" * 64,
    }

    @staticmethod
    def write_manifest(tmp_path: Path, value: object) -> Path:
        path = tmp_path / "release-manifest.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def test_verifies_manifest_and_release_identity(self, tmp_path: Path) -> None:
        path = self.write_manifest(tmp_path, self.MANIFEST)

        verifier = ReleaseManifestVerifier(
            manifest=path,
            expected_package_version="0.1.0",
            expected_source_revision=self.MANIFEST["source_revision"],
            expected_image=self.MANIFEST["image"],
        )
        assert verifier.verify() == self.MANIFEST

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("package_version", "1"),
            ("source_revision", "not-a-sha"),
            ("image", "ghcr.io/sachncs/methodos:latest"),
        ],
    )
    def test_rejects_malformed_manifest_fields(
        self, tmp_path: Path, field: str, value: str
    ) -> None:
        manifest = {**self.MANIFEST, field: value}

        with pytest.raises(ReleaseManifestError):
            ReleaseManifestVerifier(manifest=self.write_manifest(tmp_path, manifest)).verify()

    def test_rejects_unexpected_keys(self, tmp_path: Path) -> None:
        path = self.write_manifest(tmp_path, {**self.MANIFEST, "extra": "value"})
        with pytest.raises(ReleaseManifestError, match="exactly"):
            ReleaseManifestVerifier(manifest=path).verify()

    def test_rejects_identity_mismatch(self, tmp_path: Path) -> None:
        verifier = ReleaseManifestVerifier(
            manifest=self.write_manifest(tmp_path, self.MANIFEST),
            expected_source_revision="f" * 40,
        )
        with pytest.raises(ReleaseManifestError, match="source_revision mismatch"):
            verifier.verify()

    def test_run_prints_verified_identity(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        path = self.write_manifest(tmp_path, self.MANIFEST)

        assert (
            ReleaseManifestVerifier.from_argv([str(path), "--package-version", "0.1.0"]).run() == 0
        )
        assert capsys.readouterr().out.startswith("verified 0.1.0 (")

    def test_run_exits_with_usage_error_on_invalid_manifest(self, tmp_path: Path) -> None:
        path = self.write_manifest(tmp_path, [])

        with pytest.raises(SystemExit) as raised:
            ReleaseManifestVerifier.from_argv([str(path)]).run()
        assert raised.value.code == 2

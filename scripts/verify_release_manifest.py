"""Validate a Methodos release provenance manifest."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ReleaseManifestError(ValueError):
    """Raised when a release manifest is missing or malformed."""


@dataclass(frozen=True, slots=True, kw_only=True)
class ReleaseManifestVerifier:
    """Validate a release manifest and optional release identity expectations.

    Attributes:
        manifest: Path of the JSON manifest.
        expected_package_version: Required `package_version`, if any.
        expected_source_revision: Required `source_revision`, if any.
        expected_image: Required `image`, if any.
    """

    manifest: Path
    expected_package_version: str | None = None
    expected_source_revision: str | None = None
    expected_image: str | None = None

    HEX_SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")
    IMAGE_PATTERN = re.compile(r"^ghcr\.io/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@sha256:[0-9a-f]{64}$")
    VERSION_PATTERN = re.compile(
        r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$"
    )
    EXPECTED_KEYS = frozenset({"package_version", "source_revision", "image"})

    @classmethod
    def build_parser(cls) -> argparse.ArgumentParser:
        """Return the command-line parser."""
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("manifest", type=Path)
        parser.add_argument("--package-version")
        parser.add_argument("--source-revision")
        parser.add_argument("--image")
        return parser

    @classmethod
    def from_argv(cls, argv: Sequence[str] | None = None) -> ReleaseManifestVerifier:
        """Build a verifier from command-line arguments.

        Args:
            argv: Arguments to parse; `None` reads `sys.argv`.

        Returns:
            The configured verifier.
        """
        args = cls.build_parser().parse_args(argv)
        return cls(
            manifest=args.manifest,
            expected_package_version=args.package_version,
            expected_source_revision=args.source_revision,
            expected_image=args.image,
        )

    @classmethod
    def load(cls, path: Path) -> dict[str, str]:
        """Load and validate a release manifest from `path`.

        Raises:
            ReleaseManifestError: If the file is unreadable or malformed.
        """
        try:
            raw: Any = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ReleaseManifestError(f"cannot read valid JSON from {path}: {exc}") from exc

        if not isinstance(raw, dict):
            raise ReleaseManifestError("manifest must be a JSON object")
        if set(raw) != cls.EXPECTED_KEYS:
            raise ReleaseManifestError(
                f"manifest keys must be exactly {sorted(cls.EXPECTED_KEYS)}, got {sorted(raw)}"
            )
        if any(not isinstance(value, str) or not value for value in raw.values()):
            raise ReleaseManifestError("manifest values must be non-empty strings")

        manifest = {key: raw[key] for key in cls.EXPECTED_KEYS}
        if not cls.VERSION_PATTERN.fullmatch(manifest["package_version"]):
            raise ReleaseManifestError("package_version must be a semantic version")
        if not cls.HEX_SHA_PATTERN.fullmatch(manifest["source_revision"]):
            raise ReleaseManifestError(
                "source_revision must be a 40-character lowercase commit SHA"
            )
        if not cls.IMAGE_PATTERN.fullmatch(manifest["image"]):
            raise ReleaseManifestError("image must be a GHCR image pinned to a sha256 digest")
        return manifest

    def verify(self) -> dict[str, str]:
        """Validate the manifest and the configured identity expectations.

        Returns:
            The validated manifest.

        Raises:
            ReleaseManifestError: If the manifest is malformed or does not match.
        """
        manifest = self.load(self.manifest)
        expectations = {
            "package_version": self.expected_package_version,
            "source_revision": self.expected_source_revision,
            "image": self.expected_image,
        }
        for name, expected in expectations.items():
            if expected is not None and manifest[name] != expected:
                raise ReleaseManifestError(
                    f"{name} mismatch: expected {expected!r}, got {manifest[name]!r}"
                )
        return manifest

    def run(self) -> int:
        """Run the release manifest verifier and return a shell exit status."""
        try:
            manifest = self.verify()
        except ReleaseManifestError as exc:
            self.build_parser().error(str(exc))
        print(
            f"verified {manifest['package_version']} "
            f"({manifest['source_revision']}) -> {manifest['image']}"
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(ReleaseManifestVerifier.from_argv().run())

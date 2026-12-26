"""Enforce: no underscore names, no free or nested functions, no lambdas."""

from __future__ import annotations

from tests.conventions.checker import ConventionChecker


class TestCodeConventions:
    """The package, tests, scripts, examples and eval code follow the house rules."""

    def test_no_convention_violations(self) -> None:
        found = ConventionChecker().violations()
        listing = "\n".join(item.render() for item in found)
        assert not found, f"{len(found)} convention violations:\n{listing}"

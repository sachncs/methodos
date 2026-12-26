"""Enforce: no underscore names, no free or nested functions, no lambdas."""

from __future__ import annotations

from tests.conventions.checker import ConventionChecker


class TestCodeConventions:
    """The violation count may only go down, and the ceiling must stay tight."""

    def test_violations_do_not_exceed_baseline(self) -> None:
        checker = ConventionChecker()
        count = len(checker.violations())
        ceiling = checker.baseline()
        assert count <= ceiling, (
            f"{count} convention violations exceed the ceiling of {ceiling}; "
            "run `python -m tests.conventions.checker` to list them"
        )

    def test_baseline_is_tight(self) -> None:
        checker = ConventionChecker()
        count = len(checker.violations())
        ceiling = checker.baseline()
        assert count >= ceiling, (
            f"violations dropped to {count}; lower tests/conventions/violations.txt "
            f"from {ceiling} to {count}"
        )

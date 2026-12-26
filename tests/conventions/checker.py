"""AST checker for the repository's structural conventions.

Rules (each occurrence is one violation):
- `underscore-name`: a defined name, argument, import alias or attribute whose
  name starts with a single underscore (dunders and a bare `_` are allowed).
- `private-attribute`: any `obj._name` attribute access.
- `private-string`: a `"_name"` string passed to `setattr`, `getattr`,
  `hasattr`, `delattr` or `monkeypatch.setattr`.
- `free-function`: a function defined at module level.
- `nested-function`: a function defined inside another function.
- `lambda`: any lambda expression.
"""

from __future__ import annotations

import ast
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Violation:
    """One convention violation."""

    path: str
    line: int
    rule: str
    detail: str

    def render(self) -> str:
        """Return a `path:line rule detail` string."""
        return f"{self.path}:{self.line} {self.rule} {self.detail}"


class ConventionVisitor(ast.NodeVisitor):
    """Collects violations from one parsed module."""

    PRIVATE = re.compile(r"^_[^_]")
    REFLECTION_CALLS = frozenset({"setattr", "getattr", "hasattr", "delattr"})

    def __init__(self, path: str) -> None:
        """Initialize the visitor for the module at `path`."""
        self.path = path
        self.violations: list[Violation] = []
        self.function_depth = 0
        self.class_depth = 0

    def is_private(self, name: str | None) -> bool:
        """Return whether `name` uses the single-underscore convention."""
        return bool(name) and bool(self.PRIVATE.match(name or ""))

    def add(self, node: ast.AST, rule: str, detail: str) -> None:
        """Record a violation located at `node`."""
        self.violations.append(Violation(self.path, getattr(node, "lineno", 0), rule, detail))

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        """Check a function definition."""
        self.check_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        """Check an async function definition."""
        self.check_function(node)

    def check_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        """Apply function-level rules and recurse."""
        if self.function_depth > 0:
            self.add(node, "nested-function", node.name)
        elif self.class_depth == 0:
            self.add(node, "free-function", node.name)
        if self.is_private(node.name):
            self.add(node, "underscore-name", node.name)
        arguments = node.args
        for argument in (
            *arguments.posonlyargs,
            *arguments.args,
            *arguments.kwonlyargs,
            *(item for item in (arguments.vararg, arguments.kwarg) if item),
        ):
            if self.is_private(argument.arg):
                self.add(argument, "underscore-name", argument.arg)
        self.function_depth += 1
        self.generic_visit(node)
        self.function_depth -= 1

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        """Check a class definition."""
        if self.is_private(node.name):
            self.add(node, "underscore-name", node.name)
        saved_depth = self.function_depth
        self.function_depth = 0
        self.class_depth += 1
        self.generic_visit(node)
        self.class_depth -= 1
        self.function_depth = saved_depth

    def visit_Lambda(self, node: ast.Lambda) -> None:
        """Flag a lambda."""
        self.add(node, "lambda", "lambda")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        """Flag a private name being bound."""
        if isinstance(node.ctx, ast.Store) and self.is_private(node.id):
            self.add(node, "underscore-name", node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        """Flag access to a private attribute."""
        if self.is_private(node.attr):
            self.add(node, "private-attribute", node.attr)
        self.generic_visit(node)

    def visit_alias(self, node: ast.alias) -> None:
        """Flag private import names and aliases."""
        for name in (node.name.split(".")[-1], node.asname):
            if self.is_private(name):
                self.add(node, "underscore-name", str(name))

    def visit_Call(self, node: ast.Call) -> None:
        """Flag reflection on private names via string literals."""
        function = node.func
        name = function.id if isinstance(function, ast.Name) else None
        if isinstance(function, ast.Attribute):
            name = function.attr
        if name in self.REFLECTION_CALLS:
            for argument in node.args[1:2]:
                if isinstance(argument, ast.Constant) and self.is_private(str(argument.value)):
                    self.add(node, "private-string", str(argument.value))
        self.generic_visit(node)


class ConventionChecker:
    """Runs `ConventionVisitor` over the repository's Python sources."""

    ROOT = Path(__file__).resolve().parents[2]
    SOURCE_DIRECTORIES = ("methodos", "eval", "scripts", "examples", "tests")
    BASELINE = Path(__file__).resolve().parent / "violations.txt"

    def sources(self) -> list[Path]:
        """Return every Python file covered by the conventions."""
        files: list[Path] = []
        for directory in self.SOURCE_DIRECTORIES:
            files.extend(sorted((self.ROOT / directory).rglob("*.py")))
        return files

    def violations(self) -> list[Violation]:
        """Return all violations in the repository."""
        found: list[Violation] = []
        for path in self.sources():
            visitor = ConventionVisitor(str(path.relative_to(self.ROOT)))
            visitor.visit(ast.parse(path.read_text(), filename=str(path)))
            found.extend(visitor.violations)
        return found

    def baseline(self) -> int:
        """Return the committed violation ceiling (0 when no file exists)."""
        return int(self.BASELINE.read_text().strip()) if self.BASELINE.exists() else 0

    def summary(self) -> str:
        """Return per-rule and per-file counts plus every violation."""
        found = self.violations()
        by_rule = Counter(item.rule for item in found)
        by_file = Counter(item.path for item in found)
        lines = [f"total {len(found)}"]
        lines += [f"  {rule}: {count}" for rule, count in by_rule.most_common()]
        lines += [f"  {path}: {count}" for path, count in by_file.most_common()]
        lines += [item.render() for item in found]
        return "\n".join(lines)


if __name__ == "__main__":
    sys.stdout.write(ConventionChecker().summary() + "\n")

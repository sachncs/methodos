"""The docs name only symbols, paths and links that exist, and their samples run."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import ClassVar

import pytest

from scripts.doc_reference_check import (
    ApiReferenceGenerator,
    DocCommand,
    DocProblem,
    DocReferenceChecker,
    MarkdownDocument,
    ScriptedCompletion,
)
from tests.support.base import MethodosTestCase


class DocCheckCase(MethodosTestCase):
    """Shared checker over the repository."""

    ROOT: ClassVar[Path] = Path(__file__).resolve().parents[2]
    CHECKER: ClassVar[DocReferenceChecker] = DocReferenceChecker(root=ROOT)
    DOCUMENTS: ClassVar[list[Path]] = CHECKER.documents()
    IDS: ClassVar[list[str]] = CHECKER.document_ids()

    @staticmethod
    def rendered(problems: list[DocProblem]) -> list[str]:
        """Return problems as `path:line rule detail` strings."""
        return [problem.render() for problem in problems]


class TestRepositoryDocs(DocCheckCase):
    """Every checked document is consistent with the code."""

    def test_documents_cover_readme_docs_and_guides(self) -> None:
        assert {"README.md", "CONTRIBUTING.md", "docs/architecture.md"} <= set(self.IDS)
        assert "site/src/guides/getting-started.md" in self.IDS

    def test_api_reference_is_current(self) -> None:
        assert ApiReferenceGenerator(root=self.ROOT).is_current(), (
            "run `uv run python scripts/doc_reference_check.py generate`"
        )

    @pytest.mark.parametrize("path", DocCheckCase.DOCUMENTS, ids=DocCheckCase.IDS)
    def test_references_resolve(self, path: Path) -> None:
        document = self.CHECKER.parse(path)
        assert self.rendered(self.CHECKER.check_references(document)) == []

    @pytest.mark.parametrize("path", DocCheckCase.DOCUMENTS, ids=DocCheckCase.IDS)
    def test_links_resolve(self, path: Path) -> None:
        document = self.CHECKER.parse(path)
        assert self.rendered(self.CHECKER.check_links(document)) == []

    @pytest.mark.parametrize("path", DocCheckCase.DOCUMENTS, ids=DocCheckCase.IDS)
    def test_scores_are_paper_reported(self, path: Path) -> None:
        document = self.CHECKER.parse(path)
        assert self.rendered(self.CHECKER.check_scores(document)) == []

    @pytest.mark.parametrize("path", DocCheckCase.DOCUMENTS, ids=DocCheckCase.IDS)
    def test_samples_run(self, path: Path, tmp_path: Path) -> None:
        document = self.CHECKER.parse(path)
        assert self.rendered(self.CHECKER.run_samples(document, tmp_path)) == []

    def test_getting_started_samples_are_checked(self) -> None:
        guide = self.CHECKER.parse(self.ROOT / "site/src/guides/getting-started.md")
        runnable = [sample for sample in guide.samples if not sample.skipped]
        assert len(runnable) >= 4


class TestCheckerCatchesProblems(DocCheckCase):
    """The checker reports broken references, links, scores and samples."""

    def document(self, tmp_path: Path, text: str) -> MarkdownDocument:
        """Write `text` to a Markdown file under `tmp_path` and parse it."""
        path = tmp_path / "doc.md"
        path.write_text(text)
        return MarkdownDocument.parse(path, tmp_path)

    def test_removed_module_and_missing_attribute(self, tmp_path: Path) -> None:
        document = self.document(
            tmp_path,
            "Use `methodos.repo.build_repository` or `PGAdapter.missing`, "
            "not `PGAdapter.guidance_hops`.\n",
        )
        details = [problem.detail for problem in self.CHECKER.check_references(document)]
        assert len(details) == 2
        assert details[0].startswith("methodos.repo.build_repository")
        assert details[1].startswith("PGAdapter.missing")

    def test_unknown_keyword_and_path_symbol(self, tmp_path: Path) -> None:
        document = self.document(
            tmp_path,
            "`PGAdapter(hops=2)` and `methodos/adapter.py::PGAdapter.nothing` "
            "and `docs/missing.md`.\n",
        )
        rules = self.rendered(self.CHECKER.check_references(document))
        assert len(rules) == 3

    def test_telemetry_names_and_entry_points_resolve(self, tmp_path: Path) -> None:
        document = self.document(
            tmp_path,
            "`methodos.http.request`, `methodos.storage.load_graph`, `methodos.service.asgi:app`, "
            "`EvolutionState.validation.mean_score`, `methodos/domain/schema.py::Attribute.condition`\n",
        )
        assert self.CHECKER.check_references(document) == []

    def test_missing_entry_points_are_reported_without_importing(self, tmp_path: Path) -> None:
        document = self.document(
            tmp_path,
            "`methodos.service:app` and `methodos.service.asgi:missing` and "
            "`methodos.service.asgi.missing`\n",
        )
        details = [problem.detail for problem in self.CHECKER.check_references(document)]
        assert len(details) == 3
        assert details[0].startswith("methodos.service:app")

    def test_historical_section_is_not_checked(self, tmp_path: Path) -> None:
        document = self.document(
            tmp_path,
            "## Removed\n\n<!-- doc-test: historical -->\n\n`methodos.graph`\n\n## Next\n\n"
            "`methodos.graph`\n",
        )
        problems = self.CHECKER.check_references(document)
        assert [problem.line for problem in problems] == [9]

    def test_broken_links_and_anchors(self, tmp_path: Path) -> None:
        (tmp_path / "other.md").write_text("# Other\n\n## Real heading\n")
        document = self.document(
            tmp_path,
            "# Doc\n\n[a](other.md#real-heading) [b](other.md#missing) [c](missing.md) "
            "[d](#doc) [e](#nowhere) [f](https://example.com/x)\n",
        )
        details = [problem.detail for problem in self.CHECKER.check_links(document)]
        assert details == [
            "other.md#missing: no heading #missing",
            "missing.md: missing.md does not exist",
            "#nowhere: no heading #nowhere",
        ]

    def test_scores_need_a_paper_label(self, tmp_path: Path) -> None:
        document = self.document(
            tmp_path,
            "## Results\n\nWe score 66.30 EM.\n\nThe paper reports 78.79 F1.\n\n"
            "Coverage is 99.5% and the default is `30.0`.\n",
        )
        problems = self.CHECKER.check_scores(document)
        assert [problem.line for problem in problems] == [3]

    def test_failing_sample_is_reported_and_skip_marker_honoured(self, tmp_path: Path) -> None:
        document = self.document(
            tmp_path,
            "```python\nvalue = 1\n```\n\n<!-- doc-test: skip needs a key -->\n"
            "```python\nraise RuntimeError('skipped')\n```\n\n"
            "```python\nassert value == 2, 'shared namespace'\n```\n",
        )
        problems = self.CHECKER.run_samples(document, tmp_path)
        assert [problem.line for problem in problems] == [10]
        assert "shared namespace" in problems[0].detail

    def test_samples_run_in_the_working_directory(self, tmp_path: Path) -> None:
        document = self.document(
            tmp_path,
            "```python\nimport os\nfrom pathlib import Path\n"
            "assert Path.cwd() == Path(os.environ['PGRAPH_HOME']).parent\n```\n",
        )
        assert self.CHECKER.run_samples(document, tmp_path) == []

    def test_slugs_follow_github_rules(self, tmp_path: Path) -> None:
        document = self.document(tmp_path, "# Title\n\n## `methodos.adapter`\n\n## Title\n")
        assert document.slugs() == {"title", "methodosadapter", "title-1"}


class TestScriptedCompletion(MethodosTestCase):
    """The stand-in provider answers guidance and refiner prompts."""

    def test_refiner_prompt_gets_edits(self) -> None:
        completion = ScriptedCompletion()
        prompt = {"messages": [{"role": "user", "content": "Propose a JSON array of edits."}]}
        response = asyncio.run(completion(**prompt))
        edits = json.loads(response["choices"][0]["message"]["content"])
        assert [edit["kind"] for edit in edits] == ["add_node", "add_edge", "add_edge"]
        assert completion.calls == 1

    def test_other_prompts_get_guidance(self) -> None:
        response = asyncio.run(ScriptedCompletion()(messages=[{"content": "subgraph"}]))
        assert response["choices"][0]["message"]["content"] == ScriptedCompletion.GUIDANCE


class TestDocCommand(MethodosTestCase):
    """Command-line parsing."""

    def test_parses_subcommands(self) -> None:
        assert DocCommand.from_argv(["check"]).action == "check"
        assert DocCommand.from_argv(["generate"]).root == DocCommand.ROOT

    def test_requires_a_subcommand(self) -> None:
        with pytest.raises(SystemExit):
            DocCommand.from_argv([])

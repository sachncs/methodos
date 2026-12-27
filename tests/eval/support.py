"""Shared doubles and fixtures for the HotpotQA harness tests."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar

import pytest
from pydantic import BaseModel

from eval.hotpotqa.records import GitState, RunManifest, RunMode, RunRecord
from eval.hotpotqa.scoring import EvalResult
from eval.hotpotqa.tasks import HotpotQADataset
from methodos.guidance import GuidancePrompt
from tests.support.base import MethodosTestCase


class FixtureLLM:
    """Deterministic `LLMClient` for the bundled HotpotQA fixture.

    Guidance requests get a fixed paragraph. Solver requests carrying
    procedural guidance get the gold answer; unguided requests get the
    scripted baseline answer, or `unknown` when none is scripted.

    Attributes:
        gold: Question to gold answer.
        baseline: Question to the answer given without guidance.
        guidance_calls: Number of guidance requests served.
        solver_calls: Number of solver requests served.
    """

    GUIDANCE: ClassVar[str] = "Search each entity in turn, then answer."

    def __init__(self, *, gold: Mapping[str, str], baseline: Mapping[str, str]) -> None:
        """Initialize the double.

        Args:
            gold: Question to gold answer.
            baseline: Question to the answer given without guidance.
        """
        self.gold = dict(gold)
        self.baseline = dict(baseline)
        self.guidance_calls = 0
        self.solver_calls = 0

    async def complete(
        self,
        *,
        system: str,
        user: str,
        json_schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
        budget_scope: str | None = None,
    ) -> str:
        """Return the scripted completion for `user`."""
        if system == GuidancePrompt.SYSTEM_PROMPT:
            self.guidance_calls += 1
            return self.GUIDANCE
        self.solver_calls += 1
        question = user.rsplit("Question: ", 1)[1].strip()
        if "PROCEDURAL GUIDANCE" in user:
            return f"Answer: {self.gold[question]}"
        return f"Answer: {self.baseline.get(question, 'unknown')}"

    async def close(self) -> None:
        """Release nothing; the double owns no resources."""


class EvalTestCase(MethodosTestCase):
    """Base class with fixtures shared by the harness tests."""

    FIXTURE_DIR: ClassVar[Path] = Path(__file__).resolve().parent / "fixtures"

    @pytest.fixture
    def fixture_dataset(self) -> HotpotQADataset:
        """Return the bundled six-task HotpotQA-shaped fixture."""
        return HotpotQADataset(directory=self.FIXTURE_DIR, split="fixture")

    @pytest.fixture
    def results_dir(self, tmp_path: Path) -> Path:
        """Return a temporary results root."""
        return tmp_path / "results"

    @staticmethod
    def result(task_id: str, *, em: float, f1: float, with_pg: bool = False) -> EvalResult:
        """Return a result row with the given scores."""
        return EvalResult(
            task_id=task_id,
            question=f"Q{task_id}",
            expected_answer="A",
            predicted_answer="A" if em else "B",
            with_pg=with_pg,
            em=em,
            f1=f1,
        )

    @classmethod
    def record(
        cls,
        *,
        mode: RunMode,
        seed: int,
        scores: Mapping[str, tuple[float, float]],
    ) -> RunRecord:
        """Return a run record with `(em, f1)` scores per task id."""
        manifest = RunManifest.create(
            mode=mode,
            model="fake-model",
            seed=seed,
            task_ids=list(scores),
            dataset_split="fixture",
            git=GitState(commit="abc123", dirty=False),
            package_version="0.0.0",
            guidance={"graph_id": None},
            evolution=None,
        )
        results = tuple(
            cls.result(task_id, em=em, f1=f1, with_pg=mode is RunMode.GRAPH_GUIDED)
            for task_id, (em, f1) in scores.items()
        )
        return RunRecord(manifest=manifest, results=results)

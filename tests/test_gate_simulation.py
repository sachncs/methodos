"""Tests for the no-op gate simulation harness."""

from __future__ import annotations

import random

import pytest

from methodos.evolution import MeanScoreGate, PairedBootstrapGate
from scripts.gate_simulation import GateSimulation
from tests.support.base import MethodosTestCase


class TestGateSimulation(MethodosTestCase):
    """False-acceptance rates of the acceptance gates on no-op candidates."""

    def test_mean_score_gate_accepts_about_half_of_no_op_rounds(self) -> None:
        rate = GateSimulation().false_acceptance_rate(MeanScoreGate())
        assert 0.4 <= rate <= 0.65

    def test_paired_bootstrap_gate_rarely_accepts_no_op_rounds(self) -> None:
        rate = GateSimulation().false_acceptance_rate(PairedBootstrapGate())
        assert rate <= 0.05

    def test_rounds_are_reproducible(self) -> None:
        simulation = GateSimulation(rounds=20, seed=3)
        assert simulation.report() == simulation.report()

    def test_batch_has_one_result_per_task(self) -> None:
        batch = GateSimulation(tasks=7).batch(random.Random(0))
        assert len(batch.results) == 7

    def test_from_argv_reads_parameters(self) -> None:
        simulation = GateSimulation.from_argv(
            ["--rounds", "5", "--tasks", "9", "--success-rate", "0.3", "--seed", "4"]
        )
        assert simulation == GateSimulation(rounds=5, tasks=9, success_rate=0.3, seed=4)

    def test_run_prints_every_gate(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert GateSimulation(rounds=10).run() == 0
        output = capsys.readouterr().out
        for name in GateSimulation().gates():
            assert f"{name}: false_acceptance_rate=" in output

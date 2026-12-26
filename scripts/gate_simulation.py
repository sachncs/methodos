"""Simulate no-op evolution rounds and report each acceptance gate's false-acceptance rate.

A no-op candidate is indistinguishable from the incumbent: on every one of
`tasks` validation tasks both graphs succeed independently with probability
`success_rate`. Any acceptance of such a candidate is a false acceptance, so
the rate measures how often a gate admits a change that does not help.
"""

from __future__ import annotations

import argparse
import random
from collections.abc import Sequence
from dataclasses import dataclass

from methodos.evolution import (
    AcceptanceGate,
    MeanScoreGate,
    PairedBootstrapGate,
    RolloutBatch,
    RolloutResult,
)
from methodos.logs import LoggingConfigurator
from methodos.storage import Task, Trajectory


@dataclass(frozen=True, slots=True, kw_only=True)
class GateSimulation:
    """Runs no-op rounds through every acceptance gate.

    Attributes:
        rounds: Number of simulated evolution rounds.
        tasks: Validation tasks per round.
        success_rate: Per-task success probability of both graphs.
        seed: Seed of the random generator; each gate replays the same rounds.
    """

    rounds: int = 200
    tasks: int = 50
    success_rate: float = 0.6
    seed: int = 0

    @classmethod
    def build_parser(cls) -> argparse.ArgumentParser:
        """Return the command-line parser."""
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--rounds", type=int, default=200)
        parser.add_argument("--tasks", type=int, default=50)
        parser.add_argument("--success-rate", type=float, default=0.6)
        parser.add_argument("--seed", type=int, default=0)
        return parser

    @classmethod
    def from_argv(cls, argv: Sequence[str] | None = None) -> GateSimulation:
        """Build a simulation from command-line arguments.

        Args:
            argv: Arguments to parse; `None` reads `sys.argv`.

        Returns:
            The configured simulation.
        """
        args = cls.build_parser().parse_args(argv)
        return cls(
            rounds=args.rounds, tasks=args.tasks, success_rate=args.success_rate, seed=args.seed
        )

    def gates(self) -> dict[str, AcceptanceGate]:
        """Return the gates under test keyed by display name."""
        return {
            "MeanScoreGate": MeanScoreGate(),
            "PairedBootstrapGate": PairedBootstrapGate(seed=self.seed),
        }

    def batch(self, rng: random.Random) -> RolloutBatch:
        """Draw one validation batch of Bernoulli task outcomes.

        Args:
            rng: Source of randomness.

        Returns:
            One result per task.
        """
        results = []
        for index in range(self.tasks):
            success = rng.random() < self.success_rate
            trajectory = Trajectory(
                task=Task(query=f"task-{index}"), steps=(), score=1.0 if success else 0.0
            )
            results.append(RolloutResult(trajectory=trajectory, success=success))
        return RolloutBatch(results=tuple(results))

    def false_acceptance_rate(self, gate: AcceptanceGate) -> float:
        """Return the fraction of no-op rounds that `gate` accepts.

        Args:
            gate: Gate under test.

        Returns:
            Accepted rounds divided by `rounds`.
        """
        rng = random.Random(self.seed)
        accepted = 0
        for _ in range(self.rounds):
            incumbent = self.batch(rng)
            candidate = self.batch(rng)
            accepted += gate.accepts(candidate=candidate, incumbent=incumbent)
        return accepted / self.rounds

    def report(self) -> dict[str, float]:
        """Return the false-acceptance rate of every gate keyed by name."""
        return {name: self.false_acceptance_rate(gate) for name, gate in self.gates().items()}

    def run(self) -> int:
        """Print each gate's false-acceptance rate and return a shell exit status."""
        print(
            f"no-op rounds={self.rounds} tasks={self.tasks} "
            f"success_rate={self.success_rate} seed={self.seed}"
        )
        for name, rate in self.report().items():
            print(f"{name}: false_acceptance_rate={rate:.3f}")
        return 0


if __name__ == "__main__":
    LoggingConfigurator.from_env().configure()
    raise SystemExit(GateSimulation.from_argv().run())

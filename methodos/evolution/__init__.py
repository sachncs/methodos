"""Offline self-evolution of procedural graphs (paper §3.3, Algorithm 1)."""

from __future__ import annotations

from methodos.evolution.engine import (
    EvolutionEngine,
    EvolutionState,
    RoundOutcome,
    TrainingStrides,
)
from methodos.evolution.gate import (
    AcceptanceGate,
    MeanScoreGate,
    PairedBootstrapGate,
    PreparedCandidate,
    StructuralCheck,
)
from methodos.evolution.memory import Rejection, RejectionMemory
from methodos.evolution.refiner import Refiner, RefinerResponseParser, TraceTail
from methodos.evolution.rollout import (
    ActionExecutor,
    BinaryScorer,
    NullActionExecutor,
    RolloutBatch,
    RolloutResult,
    RolloutRunner,
    TaskScorer,
)

__all__ = [
    "AcceptanceGate",
    "ActionExecutor",
    "BinaryScorer",
    "EvolutionEngine",
    "EvolutionState",
    "MeanScoreGate",
    "NullActionExecutor",
    "PairedBootstrapGate",
    "PreparedCandidate",
    "Refiner",
    "RefinerResponseParser",
    "Rejection",
    "RejectionMemory",
    "RolloutBatch",
    "RolloutResult",
    "RolloutRunner",
    "RoundOutcome",
    "StructuralCheck",
    "TaskScorer",
    "TraceTail",
    "TrainingStrides",
]

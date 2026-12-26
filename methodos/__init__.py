"""methodos — self-evolving procedural graph adapter for LLM agents."""

from __future__ import annotations

from importlib.metadata import version

from methodos.adapter import AgentState, GuidanceCache, PGAdapter, Solver
from methodos.domain.edits import (
    Edit,
    EditAddEdge,
    EditAddNode,
    EditDeleteEdge,
    EditDeleteNode,
    EditUpdateAttr,
)
from methodos.domain.schema import Attribute, Edge, Node, ProceduralGraph, Relation
from methodos.evolution import EvolutionEngine
from methodos.llm import LiteLLMClient, LLMClient
from methodos.storage import Repository, StorageSettings, Task, Trajectory

__version__ = version("methodos")

__all__ = [
    "AgentState",
    "Attribute",
    "Edge",
    "Edit",
    "EditAddEdge",
    "EditAddNode",
    "EditDeleteEdge",
    "EditDeleteNode",
    "EditUpdateAttr",
    "EvolutionEngine",
    "GuidanceCache",
    "LLMClient",
    "LiteLLMClient",
    "Node",
    "PGAdapter",
    "ProceduralGraph",
    "Relation",
    "Repository",
    "Solver",
    "StorageSettings",
    "Task",
    "Trajectory",
    "__version__",
]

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
from methodos.llm import LiteLLMClient, LLMClient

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
    "GuidanceCache",
    "LLMClient",
    "LiteLLMClient",
    "Node",
    "PGAdapter",
    "ProceduralGraph",
    "Relation",
    "Solver",
    "__version__",
]

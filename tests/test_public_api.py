"""Snapshot of the public API: package exports and interface protocols."""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from types import ModuleType
from typing import ClassVar

import pytest
from typing_extensions import is_protocol

import methodos


class TestPublicApi:
    """Every change to these lists is a deliberate change to the public API."""

    EXPORTS: ClassVar[dict[str, list[str]]] = {
        "methodos": [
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
        ],
        "methodos.jobs": [
            "EvolutionJob",
            "EvolutionJobCounts",
            "EvolutionJobExecutor",
            "EvolutionJobStatus",
            "EvolutionJobWorker",
            "EvolutionWorkerHealth",
            "JOB_STATUSES",
            "JobIdempotencyConflictError",
            "JobLeaseLostError",
            "JobNotFoundError",
            "JobQuotaExceededError",
            "JobRequest",
            "JobStore",
            "PostgresEvolutionJobStore",
            "SQLiteEvolutionJobStore",
            "StoreBackedEvolutionRunner",
        ],
        "methodos.llm": [
            "BudgetExceededError",
            "CircuitBreaker",
            "CircuitOpenError",
            "FailoverLLMClient",
            "InMemoryCircuitBreaker",
            "InMemoryTokenBudget",
            "LLMClient",
            "LLMError",
            "LiteLLMClient",
            "PostgresCircuitBreaker",
            "PostgresTokenBudget",
            "RetryPolicy",
            "SQLiteCircuitBreaker",
            "SQLiteTokenBudget",
            "ScopedTokenBudget",
            "TokenBudget",
            "TokenLimits",
            "TokenPricing",
        ],
        "methodos.service": [
            "ApiApplication",
            "ApiKeyAuthenticator",
            "ApiKeyRoles",
            "BufferedReceive",
            "ErrorResponder",
            "ErrorResponse",
            "EvolutionRoutes",
            "EvolutionRunner",
            "EvolveRequest",
            "EvolveResponse",
            "GraphCreateRequest",
            "GraphRoutes",
            "GuidanceRequest",
            "GuidanceResponse",
            "HealthResponse",
            "HealthRoutes",
            "IdempotentEvolutionRunner",
            "ReadinessResponse",
            "RequestHardeningMiddleware",
            "RequestValidator",
            "ScopedBudgetFactory",
            "ServiceSettings",
            "SnapshotResponse",
            "TenantScopedEvolutionRunner",
            "TokenBudgetSettings",
            "app",
        ],
        "methodos.storage": [
            "BackupStore",
            "CorruptRecordError",
            "EvolutionEvent",
            "FilesystemRepository",
            "GraphAlreadyExistsError",
            "GraphRevisionConflictError",
            "PostgresRepository",
            "RateLimiter",
            "Repository",
            "SQLiteRepository",
            "ScoredMatch",
            "SilentVectorIndex",
            "SqliteVecIndex",
            "StorageComponent",
            "StorageSettings",
            "Task",
            "Trajectory",
            "VectorIndex",
        ],
    }
    PROTOCOLS: ClassVar[list[str]] = [
        "AcceptanceGate",
        "ActionExecutor",
        "BackupStore",
        "CircuitBreaker",
        "EvolutionJobExecutor",
        "EvolutionRunner",
        "IdempotentEvolutionRunner",
        "JobStore",
        "LLMClient",
        "RateLimiter",
        "Repository",
        "Solver",
        "TaskScorer",
        "TenantScopedEvolutionRunner",
        "TokenBudget",
        "VectorIndex",
    ]
    CURATED_PACKAGES: ClassVar[tuple[str, ...]] = (
        "methodos.cli",
        "methodos.jobs",
        "methodos.llm",
        "methodos.logs",
        "methodos.service",
        "methodos.storage",
    )

    @staticmethod
    def modules() -> list[ModuleType]:
        """Import and return `methodos` and every module below it."""
        names = [
            info.name
            for info in pkgutil.walk_packages(methodos.__path__, prefix="methodos.")
            if not info.name.rsplit(".", 1)[-1].startswith("_")
        ]
        return [methodos, *(importlib.import_module(name) for name in sorted(names))]

    @pytest.mark.parametrize("module_name", sorted(EXPORTS))
    def test_package_exports_match_snapshot(self, module_name: str) -> None:
        module = importlib.import_module(module_name)
        assert sorted(module.__all__) == self.EXPORTS[module_name]

    def test_curated_modules_declare_all(self) -> None:
        curated = [
            module
            for module in self.modules()
            if module.__name__.startswith(self.CURATED_PACKAGES) or module is methodos
        ]
        assert len(curated) > len(self.CURATED_PACKAGES)
        assert [module.__name__ for module in curated if "__all__" not in vars(module)] == []

    def test_declared_exports_resolve_without_duplicates(self) -> None:
        for module in self.modules():
            exported = vars(module).get("__all__")
            if exported is None:
                continue
            assert len(exported) == len(set(exported)), module.__name__
            assert [name for name in exported if not hasattr(module, name)] == [], module.__name__

    def test_protocol_interfaces_are_counted(self) -> None:
        protocols = {
            member.__name__
            for module in self.modules()
            for member in vars(module).values()
            if inspect.isclass(member)
            and member.__module__ == module.__name__
            and is_protocol(member)
        }
        assert sorted(protocols) == self.PROTOCOLS
        assert len(protocols) == 16

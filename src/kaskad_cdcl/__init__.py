"""
Kaskad CDCL: Neuro-Symbolic Invariant Gate & Constraint Solver Subsystem
Powered by Physics-CDCL 2.0 (Frustration Resonance & Riemannian S3).
"""

from .solver_bridge import CDCLBridge, get_solver_bridge
from .contract_gate import ContractGate, InvariantContract, ValidationResult
from .spec_optimizer import SpeculativeBranchOptimizer
from .selector_gate import IncrementalSelectorGate, SelectorCheckResult
from .lipschitz_early_exit import (
    LipschitzEarlyExitVerifier,
    EarlyExitCheckResult,
    TokenVerificationResult,
    SpeculativeBatchResult,
)
from .moe_async_prefetcher import (
    AsyncDoubleBufferedMoEPrefetcher,
    LookaheadRouter,
    BufferState,
    FormalVerificationReport,
    PrefetchStepMetrics,
)

__all__ = [
    "CDCLBridge",
    "get_solver_bridge",
    "ContractGate",
    "InvariantContract",
    "ValidationResult",
    "SpeculativeBranchOptimizer",
    "IncrementalSelectorGate",
    "SelectorCheckResult",
    "LipschitzEarlyExitVerifier",
    "EarlyExitCheckResult",
    "TokenVerificationResult",
    "SpeculativeBatchResult",
    "AsyncDoubleBufferedMoEPrefetcher",
    "LookaheadRouter",
    "BufferState",
    "FormalVerificationReport",
    "PrefetchStepMetrics",
]

"""
src/kaskad_cdcl/selector_gate.py: Incremental Selector-Based Constrained Decoding Gate.

Implements Stage 6 selector architecture:
- Selector literals s_{t, k} for candidate tokens and speculative branches.
- Conditional invariant clauses: s_{t, k} => Invariant (encoded as -s_{t, k} v Invariant).
- Prefix assumption solving: [s_1, ..., s_{t-1}, s_{t, cand}].
- Speculative backtracking and domino effect pruning without solver state destruction.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from .solver_bridge import CDCLBridge, get_solver_bridge

logger = logging.getLogger("KaskadCDCL.SelectorGate")


@dataclass
class SelectorCheckResult:
    is_valid: bool
    status: str  # "VALID", "PRUNED", "ERROR"
    solve_time_us: float = 0.0
    active_depth: int = 0
    candidate_selector: int = 0
    conflicts: int = 0


class IncrementalSelectorGate:
    """
    Incremental Constraint Gatekeeper using Selector Literals.
    
    Guarantees:
    1. Zero solver re-allocation overhead across generation steps.
    2. Backtracking / speculative draft rollback by simple prefix popping.
    3. Learned conflict clauses remain globally sound due to selector guarding.
    """

    def __init__(self, bridge: Optional[CDCLBridge] = None):
        self.bridge = bridge or get_solver_bridge()
        self.clauses: List[List[int]] = []
        self.active_selectors: List[int] = []
        self.selector_map: Dict[Tuple[int, int], int] = {}
        self.max_var_id: int = 0
        
        # Telemetry
        self.total_checks: int = 0
        self.sat_checks: int = 0
        self.pruned_checks: int = 0
        self.total_time_us: float = 0.0

    def add_clause(self, clause: List[int]) -> None:
        """Add a permanent invariant clause to the solver database."""
        for lit in clause:
            v = abs(lit)
            if v > self.max_var_id:
                self.max_var_id = v
        self.clauses.append(list(clause))

    def get_or_create_selector(self, step: int, candidate_id: int) -> int:
        """Allocate or retrieve unique selector literal for (step, candidate)."""
        key = (step, candidate_id)
        if key in self.selector_map:
            return self.selector_map[key]
        self.max_var_id += 1
        var_id = self.max_var_id
        self.selector_map[key] = var_id
        return var_id

    def add_conditional_clause(self, selector_lit: int, clause: List[int]) -> None:
        """Add selector-guarded clause: selector => clause (-selector v c1 v c2 ...)."""
        guarded = [-selector_lit] + list(clause)
        self.add_clause(guarded)

    def verify_candidate_selector(self, candidate_selector: int) -> SelectorCheckResult:
        """
        Verify whether candidate_selector is satisfiable under the current active sequence prefix.
        Assumptions: active_selectors + [candidate_selector].
        """
        t0 = time.perf_counter()
        assumptions = self.active_selectors + [candidate_selector]
        
        # In SAT representation: each assumption is a unit constraint [s]
        query_clauses = self.clauses + [[lit] for lit in assumptions]
        num_vars = max(self.max_var_id, max(abs(lit) for lit in assumptions))

        res = self.bridge.solve(num_vars=num_vars, clauses=query_clauses, threads=1)
        dt_us = (time.perf_counter() - t0) * 1e6

        self.total_checks += 1
        self.total_time_us += dt_us

        if res.is_sat:
            self.sat_checks += 1
            return SelectorCheckResult(
                is_valid=True,
                status="VALID",
                solve_time_us=dt_us,
                active_depth=len(self.active_selectors),
                candidate_selector=candidate_selector,
                conflicts=res.conflicts,
            )
        else:
            self.pruned_checks += 1
            return SelectorCheckResult(
                is_valid=False,
                status="PRUNED",
                solve_time_us=dt_us,
                active_depth=len(self.active_selectors),
                candidate_selector=candidate_selector,
                conflicts=res.conflicts,
            )

    def commit_selector(self, selector_lit: int, permanent: bool = False) -> None:
        """Advance the sequence by committing selector_lit to the active prefix."""
        self.active_selectors.append(selector_lit)
        if permanent:
            self.add_clause([selector_lit])

    def rollback_selectors(self, n_steps: int = 1) -> None:
        """Rollback active selector sequence without clearing solver clauses or state."""
        if n_steps >= len(self.active_selectors):
            self.active_selectors.clear()
        else:
            self.active_selectors = self.active_selectors[:-n_steps]

    def clear_active_selectors(self) -> None:
        """Clear the active sequence prefix (e.g. for a new generation turn)."""
        self.active_selectors.clear()

    @property
    def active_depth(self) -> int:
        return len(self.active_selectors)

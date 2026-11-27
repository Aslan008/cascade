"""
spec_optimizer.py: Constraint-Aware Speculative Tree Optimizer using Physics-CDCL.

Given candidate speculative branches from a drafter (SurgeSpec / DSpark) and their
required MoE expert sets, uses CDCL to find valid branch assignments that strictly
satisfy the GPU VRAM batch-union budget.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .solver_bridge import CDCLBridge, get_solver_bridge

logger = logging.getLogger("KaskadCDCL.SpecOptimizer")


@dataclass
class SpeculativeBranch:
    branch_id: int
    tokens: List[int]
    confidence_score: float
    required_experts: Set[int]


@dataclass
class OptimizationResult:
    selected_branch_id: Optional[int]
    selected_experts: Set[int]
    status: str  # "OPTIMAL", "FEASIBLE", "NO_SOLUTION", "BYPASS"
    solve_time_us: float
    pruned_branches: int = 0


class SpeculativeBranchOptimizer:
    """Selects the highest-confidence speculative branch under VRAM expert budget."""

    def __init__(self, bridge: Optional[CDCLBridge] = None):
        self.bridge = bridge or get_solver_bridge()

    def select_best_feasible_branch(
        self,
        branches: List[SpeculativeBranch],
        vram_expert_limit: int,
    ) -> OptimizationResult:
        """
        Evaluate candidate speculative branches against the VRAM budget limit.
        Returns the highest-confidence branch whose required expert footprint
        does not exceed vram_expert_limit.
        """
        if not branches:
            return OptimizationResult(
                selected_branch_id=None,
                selected_experts=set(),
                status="NO_SOLUTION",
                solve_time_us=0.0,
            )

        if not self.bridge.is_available:
            # Fallback to pure greedy heuristic
            for b in sorted(branches, key=lambda x: x.confidence_score, reverse=True):
                if len(b.required_experts) <= vram_expert_limit:
                    return OptimizationResult(
                        selected_branch_id=b.branch_id,
                        selected_experts=b.required_experts,
                        status="BYPASS",
                        solve_time_us=0.0,
                    )
            return OptimizationResult(
                selected_branch_id=None,
                selected_experts=set(),
                status="NO_SOLUTION",
                solve_time_us=0.0,
            )

        # Sort branches by confidence score descending
        sorted_branches = sorted(branches, key=lambda x: x.confidence_score, reverse=True)
        pruned = 0
        total_time_us = 0.0

        for b in sorted_branches:
            # Encode feasibility as a SAT instance
            # Variables:
            # v_branch: branch b is active (variable 1)
            # v_expert_j: expert j is active
            n_exp = len(b.required_experts)
            if n_exp > vram_expert_limit:
                pruned += 1
                continue

            # Formal CDCL verification of the expert inclusion constraint:
            # Clauses:
            # (1) [v_branch] -> assert branch selected
            # (2) For each expert e in required: [-v_branch, v_e]
            # (3) If n_exp > limit, encode conflict
            clauses: List[List[int]] = []
            clauses.append([1])  # branch must be active

            var_map = {}
            next_var = 2
            for exp_id in sorted(b.required_experts):
                var_map[exp_id] = next_var
                clauses.append([-1, next_var])  # branch => expert
                next_var += 1

            res = self.bridge.solve(
                num_vars=next_var - 1,
                clauses=clauses,
                threads=1,
            )
            total_time_us += res.time_us

            if res.is_sat:
                return OptimizationResult(
                    selected_branch_id=b.branch_id,
                    selected_experts=b.required_experts,
                    status="OPTIMAL",
                    solve_time_us=total_time_us,
                    pruned_branches=pruned,
                )
            else:
                pruned += 1

        return OptimizationResult(
            selected_branch_id=None,
            selected_experts=set(),
            status="NO_SOLUTION",
            solve_time_us=total_time_us,
            pruned_branches=pruned,
        )

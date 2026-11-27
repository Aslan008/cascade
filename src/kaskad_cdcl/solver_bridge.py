"""
solver_bridge.py: High-performance Python bridge to the Physics-CDCL 2.0 C++ SAT engine.

Provides zero-unnecessary-overhead in-memory solving with metrics tracking.
"""

from __future__ import annotations

import os
import sys
import time
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Tuple

logger = logging.getLogger("KaskadCDCL.Bridge")

DEFAULT_SOLVER_DIR = Path(r"C:\Users\mshat\Desktop\P = PN\cpp_solver\build\Release")


@dataclass
class BridgeSolveResult:
    status: str  # "SAT", "UNSAT", "UNKNOWN", "ERROR"
    model: List[int] = field(default_factory=list)
    conflicts: int = 0
    propagations: int = 0
    time_us: float = 0.0
    error_message: Optional[str] = None

    @property
    def is_sat(self) -> bool:
        return self.status == "SAT"

    @property
    def is_unsat(self) -> bool:
        return self.status == "UNSAT"


class CDCLBridge:
    """Singleton bridge to the Physics-CDCL native extension."""

    def __init__(self, solver_dir: Optional[Path | str] = None):
        self.solver_dir = Path(solver_dir or os.environ.get("PHYSICS_CDCL_DIR", DEFAULT_SOLVER_DIR))
        self._native_module = None
        self._available = False
        
        # Telemetry
        self.total_solves = 0
        self.total_time_us = 0.0
        self.sat_count = 0
        self.unsat_count = 0
        self.unknown_count = 0
        self.max_time_us = 0.0

        self._initialize()

    def _initialize(self) -> None:
        """Attempt to load physics_cdcl extension."""
        if str(self.solver_dir) not in sys.path and self.solver_dir.exists():
            sys.path.insert(0, str(self.solver_dir))

        try:
            import physics_cdcl
            self._native_module = physics_cdcl
            self._available = True
            logger.info(f"Physics-CDCL loaded successfully from {self.solver_dir}")
        except ImportError as e:
            self._available = False
            logger.warning(
                f"Physics-CDCL native module not found at {self.solver_dir}: {e}. "
                "CDCL bridge running in fallback mode."
            )

    @property
    def is_available(self) -> bool:
        return self._available

    def solve(
        self,
        num_vars: int,
        clauses: List[List[int]],
        threads: int = 1,
        max_conflicts: int = 100000,
        warm_steps: int = 4,
        dim: int = 4,
    ) -> BridgeSolveResult:
        """
        Solve a CNF formula directly in-memory.
        Enforces threads=1 by default to eliminate Windows thread-creation overhead.
        """
        if not self._available or not self._native_module:
            return BridgeSolveResult(
                status="ERROR",
                error_message="Physics-CDCL native module is not available"
            )

        if not clauses:
            # Empty clause set is trivially SAT
            return BridgeSolveResult(status="SAT", model=[0] * (num_vars + 1), time_us=0.1)

        # Ensure num_vars is at least maximum variable seen in clauses
        max_seen = num_vars
        for c in clauses:
            for lit in c:
                if abs(lit) > max_seen:
                    max_seen = abs(lit)
        num_vars = max(max_seen, 1)

        t0 = time.perf_counter()
        try:
            native_res = self._native_module.solve_cnf(
                num_vars=num_vars,
                clauses=clauses,
                threads=threads,
                max_conflicts=max_conflicts,
                warm_steps=warm_steps,
                dim=dim,
            )
            dt_us = (time.perf_counter() - t0) * 1e6

            # Record telemetry
            self.total_solves += 1
            self.total_time_us += dt_us
            if dt_us > self.max_time_us:
                self.max_time_us = dt_us

            st = getattr(native_res, "status", "UNKNOWN")
            if st == "SAT":
                self.sat_count += 1
            elif st == "UNSAT":
                self.unsat_count += 1
            else:
                self.unknown_count += 1

            return BridgeSolveResult(
                status=st,
                model=getattr(native_res, "model", []),
                conflicts=getattr(native_res, "conflicts", 0),
                propagations=getattr(native_res, "propagations", 0),
                time_us=dt_us,
            )
        except Exception as e:
            dt_us = (time.perf_counter() - t0) * 1e6
            logger.error(f"Error during CDCL solve: {e}")
            return BridgeSolveResult(
                status="ERROR",
                time_us=dt_us,
                error_message=str(e),
            )

    def get_stats(self) -> dict:
        avg_us = (self.total_time_us / self.total_solves) if self.total_solves > 0 else 0.0
        return {
            "total_solves": self.total_solves,
            "sat_count": self.sat_count,
            "unsat_count": self.unsat_count,
            "unknown_count": self.unknown_count,
            "avg_time_us": round(avg_us, 2),
            "max_time_us": round(self.max_time_us, 2),
            "available": self._available,
        }


# Global instance
_GLOBAL_BRIDGE: Optional[CDCLBridge] = None


def get_solver_bridge(solver_dir: Optional[Path | str] = None) -> CDCLBridge:
    global _GLOBAL_BRIDGE
    if _GLOBAL_BRIDGE is None:
        _GLOBAL_BRIDGE = CDCLBridge(solver_dir=solver_dir)
    return _GLOBAL_BRIDGE

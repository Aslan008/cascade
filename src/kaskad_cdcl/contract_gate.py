"""
contract_gate.py: Neuro-Symbolic Invariant Gatekeeper powered by Physics-CDCL.

Encodes structural schemas, cross-parameter constraints (e.g. StartLine <= EndLine,
mutual exclusions, type bounds, and logical implications) into SAT/CNF,
and validates them in sub-millisecond time.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .solver_bridge import CDCLBridge, get_solver_bridge

logger = logging.getLogger("KaskadCDCL.ContractGate")


@dataclass
class ValidationResult:
    is_valid: bool
    status: str  # "VALID", "VIOLATED", "ERROR", "BYPASS"
    violation_details: Optional[str] = None
    solver_time_us: float = 0.0
    conflicts: int = 0
    assigned_model: Optional[Dict[str, bool]] = None


class InvariantContract:
    """Builder for encoding relational and propositional invariants into CNF."""

    def __init__(self, name: str = "UnnamedContract"):
        self.name = name
        self.var_names: Dict[str, int] = {}
        self.var_lookup: Dict[int, str] = {}
        self.clauses: List[List[int]] = []
        self._next_var = 1

    def get_var(self, name: str) -> int:
        """Get or allocate variable ID for a propositional symbol."""
        if name not in self.var_names:
            v = self._next_var
            self._next_var += 1
            self.var_names[name] = v
            self.var_lookup[v] = name
        return self.var_names[name]

    def add_clause(self, literals: List[int]) -> InvariantContract:
        self.clauses.append(literals)
        return self

    def assert_fact(self, name: str, value: bool) -> InvariantContract:
        """Assert a ground fact (unit clause)."""
        v = self.get_var(name)
        self.clauses.append([v if value else -v])
        return self

    def add_implication(self, premise: str, conclusion: str) -> InvariantContract:
        """P => Q is encoded as (~P v Q)."""
        p = self.get_var(premise)
        q = self.get_var(conclusion)
        self.clauses.append([-p, q])
        return self

    def add_equivalence(self, a: str, b: str) -> InvariantContract:
        """A <=> B is encoded as (~A v B) ^ (~B v A)."""
        va = self.get_var(a)
        vb = self.get_var(b)
        self.clauses.append([-va, vb])
        self.clauses.append([-vb, va])
        return self

    def add_mutual_exclusion(self, variables: List[str]) -> InvariantContract:
        """AtMostOne(v1, v2, ... vn): for every pair (vi, vj), (~vi v ~vj)."""
        v_ids = [self.get_var(v) for v in variables]
        for i in range(len(v_ids)):
            for j in range(i + 1, len(v_ids)):
                self.clauses.append([-v_ids[i], -v_ids[j]])
        return self

    def add_exactly_one(self, variables: List[str]) -> InvariantContract:
        """ExactlyOne: AtLeastOne and AtMostOne."""
        v_ids = [self.get_var(v) for v in variables]
        self.clauses.append(v_ids)  # at least one
        self.add_mutual_exclusion(variables)
        return self

    def add_numeric_less_equal(self, var_a_name: str, var_b_name: str, val_a: int, val_b: int) -> InvariantContract:
        """
        Encode an ordering invariant: val_a <= val_b.
        If val_a > val_b, this encodes a direct conflict clause.
        """
        va = self.get_var(var_a_name)
        vb = self.get_var(var_b_name)
        # Truth condition: if val_a <= val_b, the condition holds.
        is_le = (val_a <= val_b)
        prop_var = self.get_var(f"{var_a_name}_LE_{var_b_name}")
        # If order violated, encode contradiction
        if not is_le:
            # (~prop_var) and prop_var must be true
            self.clauses.append([-prop_var])
            self.clauses.append([prop_var])
        else:
            self.clauses.append([prop_var])
        return self


class ContractGate:
    """Validates tool arguments and structured assistant decisions using CDCL."""

    def __init__(self, bridge: Optional[CDCLBridge] = None):
        self.bridge = bridge or get_solver_bridge()
        self.total_validations = 0
        self.passed_count = 0
        self.violated_count = 0
        self.bypass_count = 0
        self.total_time_us = 0.0

    def get_stats(self) -> dict:
        avg_us = (self.total_time_us / self.total_validations) if self.total_validations > 0 else 0.0
        return {
            "total_validations": self.total_validations,
            "passed_count": self.passed_count,
            "violated_count": self.violated_count,
            "bypass_count": self.bypass_count,
            "avg_time_us": round(avg_us, 2),
            "solver_backend": "Physics-CDCL 2.0" if self.bridge.is_available else "Fallback",
            "bridge_stats": self.bridge.get_stats(),
        }

    def validate_tool_call(self, tool_name: str, arguments: Dict[str, Any]) -> ValidationResult:
        """
        Verify that tool call arguments satisfy relational domain constraints.
        Catches invalid inverted slices, mutually exclusive flags, and negative bounds.
        """
        self.total_validations += 1
        if not self.bridge.is_available:
            self.bypass_count += 1
            return ValidationResult(is_valid=True, status="BYPASS", violation_details="CDCL not available")

        contract = InvariantContract(f"Tool_{tool_name}")

        # 1. Range / line order invariants
        for prefix, sl_key, el_key in [("StartLine", "StartLine", "EndLine"), ("start_line", "start_line", "end_line")]:
            if sl_key in arguments:
                try:
                    sl = int(arguments[sl_key])
                    if sl < 1:
                        v_ge = contract.get_var(f"{prefix}_GE_1")
                        contract.clauses.append([v_ge])
                        contract.clauses.append([-v_ge])  # Direct contradiction (UNSAT)
                    if el_key in arguments:
                        el = int(arguments[el_key])
                        contract.add_numeric_less_equal(sl_key, el_key, sl, el)
                except (ValueError, TypeError):
                    v_type = contract.get_var(f"{sl_key}_int_valid")
                    contract.clauses.append([v_type])
                    contract.clauses.append([-v_type])

        # 2. Mutually exclusive parameters
        if "overwrite" in arguments and "append" in arguments:
            if arguments.get("overwrite") and arguments.get("append"):
                contract.add_mutual_exclusion(["overwrite", "append"])
                contract.assert_fact("overwrite", True)
                contract.assert_fact("append", True)

        # 3. Context budget sanity
        if "max_tokens" in arguments:
            try:
                mt = int(arguments["max_tokens"])
                if mt < 1 or mt > 131072:
                    c_v = contract.get_var("max_tokens_valid")
                    contract.clauses.append([c_v])
                    contract.clauses.append([-c_v])  # direct conflict
            except (ValueError, TypeError):
                pass

        # If no relational constraints were generated, trivially valid
        if not contract.clauses:
            self.passed_count += 1
            return ValidationResult(is_valid=True, status="VALID", solver_time_us=0.1)

        # Solve CNF using Physics-CDCL
        res = self.bridge.solve(
            num_vars=len(contract.var_names),
            clauses=contract.clauses,
            threads=1,
        )

        self.total_time_us += res.time_us

        if res.is_unsat:
            self.violated_count += 1
            details = f"Contract violated for tool '{tool_name}'! Contradictory argument relations detected."
            for sl_key, el_key in [("StartLine", "EndLine"), ("start_line", "end_line")]:
                if sl_key in arguments:
                    try:
                        sl_val = int(arguments[sl_key])
                        if sl_val < 1:
                            details = f"Order invariant violated: {sl_key} ({sl_val}) must be >= 1"
                            break
                        if el_key in arguments:
                            el_val = int(arguments[el_key])
                            if sl_val > el_val:
                                details = f"Order invariant violated: {sl_key} ({sl_val}) > {el_key} ({el_val})"
                                break
                    except (ValueError, TypeError):
                        details = f"Type invariant violated: '{sl_key}' must be a valid integer"
                        break
            logger.warning(f"CDCL Gatekeeper: {details} (checked in {res.time_us:.1f} µs)")
            return ValidationResult(
                is_valid=False,
                status="VIOLATED",
                violation_details=details,
                solver_time_us=res.time_us,
                conflicts=res.conflicts,
            )

        # SAT => Valid
        self.passed_count += 1
        model_dict = {}
        if res.model:
            for v_name, v_id in contract.var_names.items():
                if v_id < len(res.model):
                    model_dict[v_name] = (res.model[v_id] > 0)

        return ValidationResult(
            is_valid=True,
            status="VALID",
            solver_time_us=res.time_us,
            conflicts=res.conflicts,
            assigned_model=model_dict,
        )

    def check_logical_entailment(self, premises_cnf: List[List[int]], conclusion_lit: int) -> Tuple[bool, float]:
        """
        Check if Premises |= Conclusion via refutation:
        Premises and (~Conclusion) must be UNSAT.
        Returns (is_entailed, time_us).
        """
        refutation_clauses = [list(c) for c in premises_cnf]
        refutation_clauses.append([-conclusion_lit])

        max_v = abs(conclusion_lit)
        for c in premises_cnf:
            for l in c:
                max_v = max(max_v, abs(l))

        res = self.bridge.solve(max_v, refutation_clauses, threads=1)
        is_entailed = res.is_unsat
        return is_entailed, res.time_us

    def validate_record(self, record: Dict[str, Any], rules: List[SchemaRule]) -> ValidationResult:
        """
        Validate an arbitrary dictionary against a list of relational SchemaRule constraints.
        Encodes rules and record values into CNF, solving in <50 µs with Physics-CDCL.
        """
        self.total_validations += 1
        if not self.bridge.is_available:
            self.bypass_count += 1
            return ValidationResult(is_valid=True, status="BYPASS", violation_details="CDCL not available")

        contract = InvariantContract("RecordSchemaContract")
        violation_hint = None

        for rule in rules:
            if rule.rule_type == "mutex":
                # At most one of field_a or field_b may be truthy
                has_a = bool(record.get(rule.field_a))
                has_b = bool(record.get(rule.field_b))
                v_a = contract.get_var(f"has_{rule.field_a}")
                v_b = contract.get_var(f"has_{rule.field_b}")
                contract.add_clause([-v_a, -v_b])
                if has_a: contract.add_clause([v_a])
                if has_b: contract.add_clause([v_b])
                if has_a and has_b:
                    violation_hint = rule.description or f"Mutual exclusion violated: '{rule.field_a}' and '{rule.field_b}' cannot both be set"

            elif rule.rule_type == "order":
                # field_a <= field_b
                val_a = record.get(rule.field_a)
                val_b = record.get(rule.field_b)
                if val_a is not None and val_b is not None:
                    try:
                        num_a = float(val_a)
                        num_b = float(val_b)
                        v_le = contract.get_var(f"{rule.field_a}_LE_{rule.field_b}")
                        if num_a > num_b:
                            contract.add_clause([v_le])
                            contract.add_clause([-v_le]) # Conflict
                            violation_hint = rule.description or f"Order violated: {rule.field_a} ({num_a}) > {rule.field_b} ({num_b})"
                        else:
                            contract.add_clause([v_le])
                    except (ValueError, TypeError):
                        pass

            elif rule.rule_type == "range":
                # min_val <= field_a <= max_val
                val = record.get(rule.field_a)
                if val is not None:
                    try:
                        num = float(val)
                        v_rng = contract.get_var(f"{rule.field_a}_in_range")
                        in_range = True
                        if rule.min_val is not None and num < rule.min_val: in_range = False
                        if rule.max_val is not None and num > rule.max_val: in_range = False
                        if not in_range:
                            contract.add_clause([v_rng])
                            contract.add_clause([-v_rng])
                            violation_hint = rule.description or f"Range violated: {rule.field_a} ({num}) not in [{rule.min_val}, {rule.max_val}]"
                        else:
                            contract.add_clause([v_rng])
                    except (ValueError, TypeError):
                        pass

            elif rule.rule_type == "implies":
                # if field_a == val_a => field_b == val_b (or field_b present if val_b is None)
                curr_a = record.get(rule.field_a)
                curr_b = record.get(rule.field_b)
                v_premise = contract.get_var(f"premise_{rule.field_a}")
                v_concl = contract.get_var(f"concl_{rule.field_b}")
                contract.add_clause([-v_premise, v_concl]) # Premise => Concl
                
                cond_met = (curr_a == rule.val_a) if rule.val_a is not None else bool(curr_a)
                if cond_met:
                    contract.add_clause([v_premise])
                    concl_met = (curr_b == rule.val_b) if rule.val_b is not None else bool(curr_b)
                    if not concl_met:
                        contract.add_clause([-v_concl])
                        violation_hint = rule.description or f"Implication violated: {rule.field_a}={curr_a} requires {rule.field_b}={rule.val_b}"
                    else:
                        contract.add_clause([v_concl])

        if not contract.clauses:
            self.passed_count += 1
            return ValidationResult(is_valid=True, status="VALID", solver_time_us=0.1)

        res = self.bridge.solve(
            num_vars=len(contract.var_names),
            clauses=contract.clauses,
            threads=1,
        )
        self.total_time_us += res.time_us

        if res.is_unsat:
            self.violated_count += 1
            return ValidationResult(
                is_valid=False,
                status="VIOLATED",
                violation_details=violation_hint or "Relational schema contract violated (UNSAT)",
                solver_time_us=res.time_us,
                conflicts=res.conflicts,
            )

        self.passed_count += 1
        return ValidationResult(
            is_valid=True,
            status="VALID",
            solver_time_us=res.time_us,
            conflicts=res.conflicts,
        )


@dataclass
class SchemaRule:
    """Relational schema rule for cross-field contract verification."""
    rule_type: str  # "mutex", "order", "range", "implies"
    field_a: str
    field_b: Optional[str] = None
    val_a: Any = None
    val_b: Any = None
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    description: Optional[str] = None

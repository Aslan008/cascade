"""
tests/test_incremental_selector_gate.py: Formal verification tests for Stage 6 selector architecture.
"""

import pytest
from src.kaskad_cdcl.selector_gate import IncrementalSelectorGate, SelectorCheckResult
from src.kaskad_cdcl.solver_bridge import CDCLBridge, get_solver_bridge


def test_selector_gate_initialization():
    gate = IncrementalSelectorGate()
    assert gate.active_depth == 0
    assert gate.total_checks == 0


def test_get_or_create_selector_deterministic():
    gate = IncrementalSelectorGate()
    s1 = gate.get_or_create_selector(step=0, candidate_id=42)
    s2 = gate.get_or_create_selector(step=0, candidate_id=42)
    s3 = gate.get_or_create_selector(step=1, candidate_id=42)
    
    assert s1 == s2, "Same (step, candidate) must return identical selector literal"
    assert s1 != s3, "Different steps must allocate different selector literals"
    assert s1 > 0


def test_incremental_verification_and_pruning():
    gate = IncrementalSelectorGate()
    
    # Mutual exclusion between type INT (var 100) and type STR (var 101)
    PROP_INT = 100
    PROP_STR = 101
    gate.add_clause([-PROP_INT, -PROP_STR])
    
    # Step 0: Context mandates PROP_INT
    s0 = gate.get_or_create_selector(0, 1)
    gate.add_conditional_clause(s0, [PROP_INT])
    
    res0 = gate.verify_candidate_selector(s0)
    assert res0.is_valid is True
    assert res0.status == "VALID"
    
    gate.commit_selector(s0)
    assert gate.active_depth == 1
    
    # Step 1: Candidate A (INT) vs Candidate B (STR)
    s1_int = gate.get_or_create_selector(1, 10)
    s1_str = gate.get_or_create_selector(1, 11)
    
    gate.add_conditional_clause(s1_int, [PROP_INT])
    gate.add_conditional_clause(s1_str, [PROP_STR])
    
    # Candidate A satisfies prefix [s0]
    res_int = gate.verify_candidate_selector(s1_int)
    assert res_int.is_valid is True
    assert res_int.status == "VALID"
    
    # Candidate B contradicts prefix [s0]
    res_str = gate.verify_candidate_selector(s1_str)
    assert res_str.is_valid is False
    assert res_str.status == "PRUNED"


def test_domino_effect_multiple_pruned_candidates():
    gate = IncrementalSelectorGate()
    PROP_INT = 100
    PROP_STR = 101
    gate.add_clause([-PROP_INT, -PROP_STR])
    
    s0 = gate.get_or_create_selector(0, 1)
    gate.add_conditional_clause(s0, [PROP_INT])
    gate.commit_selector(s0)
    
    # 5 different candidates all requiring PROP_STR
    str_candidates = [gate.get_or_create_selector(1, c) for c in range(101, 106)]
    for sc in str_candidates:
        gate.add_conditional_clause(sc, [PROP_STR])
        
    for sc in str_candidates:
        res = gate.verify_candidate_selector(sc)
        assert res.is_valid is False
        assert res.status == "PRUNED"
        
    assert gate.pruned_checks == 5


def test_speculative_backtracking_without_state_reset():
    gate = IncrementalSelectorGate()
    PROP_A = 200
    
    s0 = gate.get_or_create_selector(0, 1)
    gate.add_conditional_clause(s0, [PROP_A])
    gate.commit_selector(s0)
    
    s1 = gate.get_or_create_selector(1, 2)
    gate.add_conditional_clause(s1, [PROP_A])
    gate.commit_selector(s1)
    
    assert gate.active_depth == 2
    
    # Candidate at step 2 contradicts PROP_A
    s2 = gate.get_or_create_selector(2, 3)
    gate.add_conditional_clause(s2, [-PROP_A])
    
    res = gate.verify_candidate_selector(s2)
    assert res.is_valid is False
    
    # Speculative rollback 2 steps
    gate.rollback_selectors(2)
    assert gate.active_depth == 0
    
    # Solver is alive and can proceed along alternative path
    s_alt = gate.get_or_create_selector(0, 99)
    gate.add_conditional_clause(s_alt, [-PROP_A])
    res_alt = gate.verify_candidate_selector(s_alt)
    assert res_alt.is_valid is True

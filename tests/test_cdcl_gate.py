"""
tests/test_cdcl_gate.py: Automated verification test suite for Kaskad CDCL integration.

Tests:
1. Physics-CDCL native bridge (SAT, UNSAT, boundaries, telemetry).
2. ContractGate and InvariantContract (line order, mutual exclusions, bounds, logical entailment).
3. SpeculativeBranchOptimizer (MoE cache and VRAM budget optimization).
4. FastAPI ElasticBridge integration (/stats, CDCL verification headers, tool call validation).
"""

import sys
import pytest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.kaskad_cdcl.solver_bridge import CDCLBridge, get_solver_bridge
from src.kaskad_cdcl.contract_gate import ContractGate, InvariantContract, SchemaRule
from src.kaskad_cdcl.spec_optimizer import SpeculativeBranch, SpeculativeBranchOptimizer


# ---------------------------------------------------------------------------
# 1. Physics-CDCL Solver Bridge Tests
# ---------------------------------------------------------------------------

class TestCDCLBridge:
    def test_bridge_initialization(self):
        bridge = get_solver_bridge()
        assert bridge is not None
        assert bridge.is_available is True, "Physics-CDCL native module must be available"

    def test_solve_simple_sat(self):
        bridge = get_solver_bridge()
        # Formula: (x1 or x2) and (not x1 or x2) -> x2 must be true
        res = bridge.solve(num_vars=2, clauses=[[1, 2], [-1, 2]], threads=1)
        assert res.is_sat is True
        assert res.is_unsat is False
        assert res.status == "SAT"
        assert res.time_us > 0
        assert len(res.model) >= 3
        # In 1-based indexing, model[2] should be positive (x2 = True)
        assert res.model[2] > 0

    def test_solve_simple_unsat(self):
        bridge = get_solver_bridge()
        # Direct contradiction: x1 and not x1
        res = bridge.solve(num_vars=1, clauses=[[1], [-1]], threads=1)
        assert res.is_unsat is True
        assert res.is_sat is False
        assert res.status == "UNSAT"
        assert res.time_us > 0

    def test_solve_empty_clauses_is_sat(self):
        bridge = get_solver_bridge()
        res = bridge.solve(num_vars=5, clauses=[], threads=1)
        assert res.is_sat is True
        assert res.status == "SAT"

    def test_telemetry_tracking(self):
        bridge = CDCLBridge()
        init_solves = bridge.total_solves
        
        bridge.solve(num_vars=2, clauses=[[1, 2]], threads=1)
        bridge.solve(num_vars=1, clauses=[[1], [-1]], threads=1)
        
        stats = bridge.get_stats()
        assert stats["total_solves"] == init_solves + 2
        assert stats["sat_count"] >= 1
        assert stats["unsat_count"] >= 1
        assert stats["avg_time_us"] > 0
        assert stats["available"] is True


# ---------------------------------------------------------------------------
# 2. ContractGate and Invariant Encoding Tests
# ---------------------------------------------------------------------------

class TestContractGate:
    @pytest.fixture
    def gate(self):
        return ContractGate()

    def test_valid_line_range_sat(self, gate):
        # Valid: StartLine 10 <= EndLine 50
        res = gate.validate_tool_call(
            tool_name="view_file",
            arguments={"AbsolutePath": "C:/repo/main.py", "StartLine": 10, "EndLine": 50}
        )
        assert res.is_valid is True
        assert res.status == "VALID"
        assert res.solver_time_us > 0
        assert res.violation_details is None

    def test_inverted_line_range_unsat(self, gate):
        # Inverted slice: StartLine 50 > EndLine 10 (Invariant violation)
        res = gate.validate_tool_call(
            tool_name="view_file",
            arguments={"AbsolutePath": "C:/repo/main.py", "StartLine": 50, "EndLine": 10}
        )
        assert res.is_valid is False
        assert res.status == "VIOLATED"
        assert "Order invariant violated" in res.violation_details
        assert res.solver_time_us > 0

    def test_negative_start_line_unsat(self, gate):
        # Non-positive StartLine
        res = gate.validate_tool_call(
            tool_name="view_file",
            arguments={"AbsolutePath": "C:/repo/main.py", "StartLine": -5, "EndLine": 10}
        )
        assert res.is_valid is False
        assert res.status == "VIOLATED"

    def test_mutual_exclusion_conflict_unsat(self, gate):
        # Conflicting flags: overwrite=True and append=True
        res = gate.validate_tool_call(
            tool_name="write_file",
            arguments={"path": "test.txt", "overwrite": True, "append": True}
        )
        assert res.is_valid is False
        assert res.status == "VIOLATED"

    def test_tool_call_without_constraints_is_valid(self, gate):
        res = gate.validate_tool_call(
            tool_name="search_web",
            arguments={"query": "Physics-CDCL SAT solver"}
        )
        assert res.is_valid is True
        assert res.status == "VALID"

    def test_logical_entailment_modus_ponens(self, gate):
        # Premises: P => Q (~1 v 2) and P (1)
        # Entails: Q (2)
        premises = [[-1, 2], [1]]
        is_entailed, dt_us = gate.check_logical_entailment(premises_cnf=premises, conclusion_lit=2)
        assert is_entailed is True
        assert dt_us > 0

    def test_gate_stats(self, gate):
        gate.validate_tool_call("view_file", {"StartLine": 1, "EndLine": 5})
        gate.validate_tool_call("view_file", {"StartLine": 5, "EndLine": 1})
        stats = gate.get_stats()
        assert stats["total_validations"] >= 2
        assert stats["passed_count"] >= 1
        assert stats["violated_count"] >= 1
        assert stats["solver_backend"] == "Physics-CDCL 2.0"


# ---------------------------------------------------------------------------
# 3. Speculative Branch Optimizer Tests
# ---------------------------------------------------------------------------

class TestSpeculativeOptimizer:
    def test_speculative_budget_optimizer(self):
        optimizer = SpeculativeBranchOptimizer()
        candidates = [
            SpeculativeBranch(branch_id=1, tokens=[10, 20], confidence_score=0.9, required_experts={1, 2}),
            SpeculativeBranch(branch_id=2, tokens=[10, 21], confidence_score=0.8, required_experts={1, 3}),
            SpeculativeBranch(branch_id=3, tokens=[15, 30], confidence_score=0.95, required_experts={4, 5, 6, 7, 8}),  # 5 experts: exceeds budget of 4
            SpeculativeBranch(branch_id=4, tokens=[10, 22], confidence_score=0.7, required_experts={2, 3}),
        ]
        result = optimizer.select_best_feasible_branch(candidates, vram_expert_limit=4)
        assert result.status == "OPTIMAL"
        assert result.selected_branch_id is not None
        assert result.selected_branch_id == 1  # Branch 3 has highest score but exceeds budget 4, so Branch 1 is chosen
        assert len(result.selected_experts) <= 4
        assert result.pruned_branches >= 1


# ---------------------------------------------------------------------------
# 4. FastAPI ElasticBridge Integration Tests
# ---------------------------------------------------------------------------

class TestElasticBridgeIntegration:
    @pytest.fixture
    def test_client(self):
        from starlette.testclient import TestClient
        from configs.elastic_bridge import app
        return TestClient(app)

    def test_stats_endpoint_includes_cdcl(self, test_client):
        response = test_client.get("/stats")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "online"
        assert "cdcl_gate_enabled" in data
        assert data["cdcl_gate_enabled"] is True
        assert "cdcl_gate" in data
        cdcl_stats = data["cdcl_gate"]
        assert cdcl_stats["solver_backend"] == "Physics-CDCL 2.0"
        assert cdcl_stats["bridge_stats"]["available"] is True

    def test_completion_intercepts_invalid_tool_call(self, test_client, monkeypatch):
        # Mock upstream llama-server responding with an invalid tool call
        class MockClientResponse:
            status = 200
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                pass
            async def json(self):
                return {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_123",
                                        "type": "function",
                                        "function": {
                                            "name": "view_file",
                                            "arguments": '{"AbsolutePath": "main.py", "StartLine": 50, "EndLine": 10}'
                                        }
                                    }
                                ]
                            },
                            "finish_reason": "tool_calls"
                        }
                    ]
                }

        class MockSession:
            def __init__(self, *args, **kwargs):
                pass
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                pass
            def post(self, *args, **kwargs):
                return MockClientResponse()

        import aiohttp
        monkeypatch.setattr(aiohttp, "ClientSession", MockSession)

        response = test_client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Read lines 50 to 10"}]}
        )

        # CDCL Gate must intercept inverted slice and return 422
        assert response.status_code == 422
        assert response.headers.get("X-CDCL-Verification") == "UNSAT"
        data = response.json()
        assert "error" in data
        assert "Order invariant violated" in data["error"]["message"]
        assert data["error"]["tool"] == "view_file"

    def test_completion_passes_valid_tool_call(self, test_client, monkeypatch):
        # Mock upstream llama-server responding with a valid tool call
        class MockClientResponse:
            status = 200
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                pass
            async def json(self):
                return {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_456",
                                        "type": "function",
                                        "function": {
                                            "name": "view_file",
                                            "arguments": '{"AbsolutePath": "main.py", "StartLine": 1, "EndLine": 40}'
                                        }
                                    }
                                ]
                            },
                            "finish_reason": "tool_calls"
                        }
                    ]
                }

        class MockSession:
            def __init__(self, *args, **kwargs):
                pass
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                pass
            def post(self, *args, **kwargs):
                return MockClientResponse()

        import aiohttp
        monkeypatch.setattr(aiohttp, "ClientSession", MockSession)

        response = test_client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Read lines 1 to 40"}]}
        )

        assert response.status_code == 200
        assert response.headers.get("X-CDCL-Verification") == "SAT"
        data = response.json()
        assert "choices" in data


# ---------------------------------------------------------------------------
# 5. SchemaRule and Record Verification Tests
# ---------------------------------------------------------------------------

class TestSchemaRuleValidation:
    def test_schema_mutex_valid_and_invalid(self):
        gate = ContractGate()
        rules = [
            SchemaRule(rule_type="mutex", field_a="is_draft", field_b="is_final", description="Cannot be both draft and final")
        ]
        # Valid: only one is true
        res1 = gate.validate_record({"is_draft": True, "is_final": False}, rules)
        assert res1.is_valid is True
        assert res1.status == "VALID"

        # Invalid: both are true
        res2 = gate.validate_record({"is_draft": True, "is_final": True}, rules)
        assert res2.is_valid is False
        assert res2.status == "VIOLATED"
        assert "Cannot be both draft and final" in res2.violation_details

    def test_schema_implication_rule(self):
        gate = ContractGate()
        rules = [
            SchemaRule(
                rule_type="implies",
                field_a="role",
                val_a="admin",
                field_b="can_delete",
                val_b=True,
                description="Admin must have can_delete=True"
            )
        ]
        # Valid admin
        res1 = gate.validate_record({"role": "admin", "can_delete": True}, rules)
        assert res1.is_valid is True

        # Invalid admin
        res2 = gate.validate_record({"role": "admin", "can_delete": False}, rules)
        assert res2.is_valid is False
        assert res2.status == "VIOLATED"
        assert "Admin must have can_delete=True" in res2.violation_details

        # Non-admin (premise not met -> vacuously valid)
        res3 = gate.validate_record({"role": "user", "can_delete": False}, rules)
        assert res3.is_valid is True

    def test_schema_range_and_order(self):
        gate = ContractGate()
        rules = [
            SchemaRule(rule_type="range", field_a="percentage", min_val=0.0, max_val=100.0),
            SchemaRule(rule_type="order", field_a="min_price", field_b="max_price")
        ]
        # Valid record
        res1 = gate.validate_record({"percentage": 50, "min_price": 10, "max_price": 20}, rules)
        assert res1.is_valid is True

        # Out of range
        res2 = gate.validate_record({"percentage": 150, "min_price": 10, "max_price": 20}, rules)
        assert res2.is_valid is False

        # Inverted order
        res3 = gate.validate_record({"percentage": 50, "min_price": 30, "max_price": 20}, rules)
        assert res3.is_valid is False

    def test_schema_speed_is_sub_millisecond(self):
        gate = ContractGate()
        rules = [
            SchemaRule(rule_type="range", field_a="percentage", min_val=0.0, max_val=100.0),
            SchemaRule(rule_type="order", field_a="min_price", field_b="max_price"),
            SchemaRule(rule_type="mutex", field_a="a", field_b="b"),
        ]
        rec = {"percentage": 75, "min_price": 10, "max_price": 50, "a": True, "b": False}
        res = gate.validate_record(rec, rules)
        assert res.is_valid is True
        # Physics-CDCL solves in microsecond range
        assert res.solver_time_us < 1000.0, f"Expected <1000 µs, got {res.solver_time_us} µs"


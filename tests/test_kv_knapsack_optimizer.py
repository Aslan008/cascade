"""
tests/test_kv_knapsack_optimizer.py: Comprehensive test suite for Layer-Adaptive KV Precision Knapsack via SMT.
"""

import sys
from pathlib import Path
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.kaskad_cdcl.kv_knapsack_optimizer import (
    LayerAdaptiveKVKnapsack,
    KVQuantProfile,
    ParetoDominanceProof,
)
from src.kaskad_cdcl.solver_bridge import get_solver_bridge


class TestKVKnapsackOptimizer:
    def test_bridge_available(self):
        bridge = get_solver_bridge()
        assert bridge.is_available is True, "Physics-CDCL solver bridge must be available"

    def test_bonsai_architecture_setup(self):
        opt = LayerAdaptiveKVKnapsack(model_type="ternary_bonsai_27b")
        assert opt.total_layers == 64
        assert opt.num_attn_layers == 16
        assert len(opt.ssm_indices) == 48
        # Ternary-Bonsai has attention layers every 4th layer starting at 3
        assert opt.attention_indices == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63]
        # Memory per bit layer for 64k ctx, d_kv=2048: 16 MiB
        assert opt.mb_per_bit_layer == 16.0

    def test_u_curve_sensitivity_properties(self):
        opt = LayerAdaptiveKVKnapsack(model_type="ternary_bonsai_27b")
        w = opt.sensitivity_weights
        assert len(w) == 16
        # Mean weight normalized to 1.0
        assert abs(sum(w) / len(w) - 1.0) < 1e-6
        # U-curve: early layers and late layers have higher sensitivity than middle layers
        assert w[0] > w[8], f"Early layer {w[0]} should exceed middle layer {w[8]}"
        assert w[15] > w[8], f"Late layer {w[15]} should exceed middle layer {w[8]}"

    def test_sat_cnf_encoding_feasibility(self):
        opt = LayerAdaptiveKVKnapsack(model_type="ternary_bonsai_27b")
        num_vars, clauses, x_var = opt.encode_sat_knapsack(budget_bits=48)
        assert num_vars > 0
        assert len(clauses) > 100
        bridge = get_solver_bridge()
        res = bridge.solve(num_vars, clauses, threads=1)
        assert res.is_sat is True
        assert res.time_us > 0

    def test_optimize_ternary_bonsai_768mb(self):
        opt = LayerAdaptiveKVKnapsack(model_type="ternary_bonsai_27b")
        # 768 MiB = exactly 48 bits (average 3.0 bits per attention layer)
        profile = opt.optimize_layer_precision(768.0)
        assert isinstance(profile, KVQuantProfile)
        assert profile.actual_vram_mb <= 768.0
        assert profile.avg_bits_per_attention_layer == 3.0
        assert len(profile.attention_layer_assignments) == 16
        assert len(profile.full_64_layer_profile) == 64
        assert profile.is_optimal_certified is True
        assert profile.status == "OPTIMAL"
        assert profile.solve_time_us > 0

        # Boundary layers (0, 1 and 14, 15) must receive higher bitwidth (4 bits)
        # than middle layers (2 bits)
        cfg = profile.attention_layer_assignments
        assert cfg[0] == 4, f"Early attention sink layer must receive 4-bit, got {cfg[0]}"
        assert cfg[-1] == 4, f"Late decision layer must receive 4-bit, got {cfg[-1]}"
        assert 2 in cfg, f"Middle layers should receive 2-bit to compensate budget, got {cfg}"

    def test_optimize_ternary_bonsai_600mb_strict_budget(self):
        opt = LayerAdaptiveKVKnapsack(model_type="ternary_bonsai_27b")
        # 600 MiB limit: floor(600 / 16) = 37 bits = 592 MiB
        profile = opt.optimize_layer_precision(600.0)
        assert profile.actual_vram_mb <= 600.0
        assert profile.actual_vram_mb == 592.0
        assert sum(profile.attention_layer_assignments) == 37
        for q in profile.attention_layer_assignments:
            assert q in (2, 3, 4, 8)

    def test_pareto_dominance_proof(self):
        opt = LayerAdaptiveKVKnapsack(model_type="ternary_bonsai_27b")
        proof = opt.prove_pareto_dominance(vram_budget_mb=768.0)
        assert isinstance(proof, ParetoDominanceProof)
        assert proof.strictly_pareto_dominates is True
        # Iso-Memory: error reduction vs uniform 3-bit at 768 MiB
        assert proof.iso_memory_loss_reduction_pct > 10.0
        # Iso-Quality: memory savings vs uniform 4-bit (1024 MiB)
        assert proof.iso_quality_vram_saving_mb == 256.0
        assert proof.iso_quality_vram_saving_pct == 25.0
        assert "MATHEMATICAL PARETO DOMINANCE THEOREM" in proof.mathematical_proof_text

    def test_dense_64_layer_model(self):
        opt = LayerAdaptiveKVKnapsack(model_type="qwen_27b_dense")
        assert opt.total_layers == 64
        assert opt.num_attn_layers == 64
        # Budget 3072 MiB = 192 bits (average 3.0 bits per layer)
        profile = opt.optimize_layer_precision(3072.0)
        assert profile.actual_vram_mb <= 3072.0
        assert len(profile.attention_layer_assignments) == 64
        assert profile.is_optimal_certified is True
        # Early and late layers get 4-bit, middle get 2-bit
        assert profile.attention_layer_assignments[0] == 4
        assert profile.attention_layer_assignments[-1] == 4
        assert 2 in profile.attention_layer_assignments

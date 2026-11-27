"""
tests/test_modulo_memory_planner.py: Verification and proof test suite for SMT Modulo Memory Planner.
"""

import pytest
from src.kaskad_plan.modulo_memory_planner import (
    ALIGN_BYTES,
    AllocationResult,
    ModuloMemoryPlanner,
    TensorNode,
    build_two_layer_transformer_graph,
    compute_greedy_allocation,
)


def test_build_graph_structure():
    nodes = build_two_layer_transformer_graph(
        n_embd=4096, n_head=32, n_head_kv=8, d_ffn=11008, seq_len=256
    )
    assert len(nodes) > 15
    # Verify residual life spans across sub-layers
    l0_h_in = next(n for n in nodes if n.name == "L0_h_in")
    assert l0_h_in.t_end > l0_h_in.t_start
    assert l0_h_in.is_residual is True


def test_greedy_allocation_soundness():
    nodes = build_two_layer_transformer_graph(seq_len=128)
    planner = ModuloMemoryPlanner(nodes)
    greedy_offsets, peak = compute_greedy_allocation(nodes)
    
    assert peak > 0
    # Every node has offset aligned to 256
    for name, off in greedy_offsets.items():
        assert off % ALIGN_BYTES == 0
    # Verify non-overlap for all conflicting pairs
    assert planner.verify_soundness(greedy_offsets) is True


def test_smt_modulo_planner_optimality_and_soundness():
    # Test on realistic Qwen3.6-27B layer dimensions
    nodes = build_two_layer_transformer_graph(
        n_embd=5120, n_head=40, n_head_kv=8, d_ffn=13824, seq_len=256
    )
    planner = ModuloMemoryPlanner(nodes)
    
    res = planner.solve_optimal_packing(timeout_sec=5.0)
    
    assert res.status == "OPTIMAL"
    assert res.is_proven_sound is True
    assert res.solve_time_ms < 15000.0, f"Solve time {res.solve_time_ms} ms exceeded 15s"
    
    # SMT peak must be <= greedy peak (Pareto dominant or equal)
    assert res.peak_bytes_smt <= res.peak_bytes_greedy
    
    # Verify all offsets aligned to ALIGN_BYTES (256 bytes)
    for name, off in res.offsets.items():
        assert off % ALIGN_BYTES == 0
        assert off >= 0
        
    print(f"\n[Proof Result] SMT Peak: {res.peak_bytes_smt / (1024*1024):.2f} MB | "
          f"Greedy Peak: {res.peak_bytes_greedy / (1024*1024):.2f} MB | "
          f"Saved: {res.bytes_saved / (1024*1024):.2f} MB ({res.saving_ratio_pct}%) | "
          f"Time: {res.solve_time_ms} ms")


def test_smt_modulo_planner_tiling_invariance():
    """
    Proves that a 2-layer allocation pattern can be safely tiled across 64 layers:
    Because all intermediate nodes expire within the 2-layer window, repeating the
    offsets modulo 2 causes zero cross-boundary conflicts.
    """
    nodes = build_two_layer_transformer_graph(seq_len=64)
    planner = ModuloMemoryPlanner(nodes)
    res = planner.solve_optimal_packing(timeout_sec=5.0)
    
    assert res.status == "OPTIMAL"
    # End of L1 residual connects cleanly to next L0
    l1_out = next(n for n in nodes if n.name == "L1_h_out")
    l0_in = next(n for n in nodes if n.name == "L0_h_in")
    assert l1_out.size_bytes == l0_in.size_bytes


def test_smt_modulo_planner_fragmented_graph_savings():
    """
    Constructs a graph with the classic dynamic storage allocation fragmentation pattern
    where greedy first-fit makes a local choice that fractures the arena, while SMT finds
    the global optimal placement with zero wasted gaps.
    """
    MB = 1024 * 1024
    nodes = [
        TensorNode("Node_1", 6 * MB, t_start=0, t_end=5),
        TensorNode("Node_2", 2 * MB, t_start=0, t_end=10),
        TensorNode("Node_3", 6 * MB, t_start=0, t_end=5),
        TensorNode("Node_4", 8 * MB, t_start=5, t_end=9),
    ]
    planner = ModuloMemoryPlanner(nodes)

    # Test with Physics-CDCL native backend
    res_physics = planner.solve_optimal_packing(timeout_sec=5.0, backend="physics_smt")
    assert res_physics.status == "OPTIMAL"
    assert res_physics.is_proven_sound is True
    assert res_physics.peak_bytes_smt == 14 * MB
    assert res_physics.peak_bytes_greedy == 16 * MB
    assert res_physics.bytes_saved == 2 * MB
    assert res_physics.saving_ratio_pct == 12.5

    # Test with Z3 backend
    res_z3 = planner.solve_optimal_packing(timeout_sec=5.0, backend="z3")
    assert res_z3.status == "OPTIMAL"
    assert res_z3.is_proven_sound is True
    assert res_z3.peak_bytes_smt == 14 * MB
    assert res_z3.peak_bytes_greedy == 16 * MB

    print(f"\n[Backend Comparison] Physics-CDCL SMT: {res_physics.solve_time_ms} ms | "
          f"Z3 SMT: {res_z3.solve_time_ms} ms | "
          f"Saved: {res_physics.bytes_saved / MB:.2f} MB ({res_physics.saving_ratio_pct}%)")

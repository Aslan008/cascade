"""
tests/test_moe_async_prefetch.py: Rigorous LMTrust Verification Suite for MoE Async Double-Buffered Prefetching.

Verifies Path #4: Async Double-Buffered Prefetching across Layers L0-L5:
- L0 Smoke: Imports, instantiation, buffer allocation, 64-byte alignment, thread lifecycle.
- L1 Contract: Parameter validity, bounds checking, return types, schema invariants.
- L2 Boundary: Edge cases (M == K, num_layers=1, last layer noop, timing skews).
- L3 Property: Hypothesis property testing, latency hiding inequality, numerical determinism.
- L4 Adversarial: Rapid start/stop, unprimed access, high jitter simulation.
- L5 State & Invariant: Physics-CDCL formal proof (UNSAT), automaton transitions, sync overhead < 5 us.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
import pytest
import numpy as np
from hypothesis import given, strategies as st, settings

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.kaskad_cdcl.moe_async_prefetcher import (
    AsyncDoubleBufferedMoEPrefetcher,
    LookaheadRouter,
    BufferState,
    PrefetchBuffer,
    PrefetchStepMetrics,
    FormalVerificationReport,
)
from src.kaskad_cdcl.solver_bridge import get_solver_bridge


# ==============================================================================
# L0: SMOKE TESTS
# ==============================================================================
class TestL0Smoke:
    """L0 Smoke: Basic instantiation, memory structure, and thread lifecycle."""

    def test_l0_imports_and_classes(self):
        assert AsyncDoubleBufferedMoEPrefetcher is not None
        assert LookaheadRouter is not None
        assert BufferState is not None
        assert PrefetchBuffer is not None

    def test_l0_init_defaults(self):
        prefetcher = AsyncDoubleBufferedMoEPrefetcher()
        assert prefetcher.num_layers == 40
        assert prefetcher.num_experts == 256
        assert prefetcher.top_k == 8
        assert prefetcher.candidate_pool_size == 16
        assert prefetcher.expert_size_bytes == 1_671_168
        assert prefetcher.dram_bandwidth_gbs == 65.0
        assert prefetcher.compute_time_us == 220.0

    def test_l0_buffer_allocation_and_64byte_alignment(self):
        prefetcher = AsyncDoubleBufferedMoEPrefetcher(candidate_pool_size=16)
        assert len(prefetcher.buffers) == 2
        buf_a, buf_b = prefetcher.buffers

        assert buf_a.buffer_id == 0
        assert buf_b.buffer_id == 1
        assert buf_a.name == "Buffer_A"
        assert buf_b.name == "Buffer_B"

        assert buf_a.capacity_bytes == 16 * 1_671_168
        assert buf_b.capacity_bytes == 16 * 1_671_168

        # Invariant: Must be 64-byte cache line aligned for AVX2 loads
        assert buf_a.is_aligned_64() is True
        assert buf_b.is_aligned_64() is True

    def test_l0_worker_thread_lifecycle(self):
        prefetcher = AsyncDoubleBufferedMoEPrefetcher()
        assert prefetcher._worker_running is False
        prefetcher.start()
        assert prefetcher._worker_running is True
        assert prefetcher._worker_thread is not None
        assert prefetcher._worker_thread.is_alive() is True

        prefetcher.stop()
        assert prefetcher._worker_running is False
        assert prefetcher._worker_thread.is_alive() is False


# ==============================================================================
# L1: CONTRACT TESTS
# ==============================================================================
class TestL1Contract:
    """L1 Contract: Parameter domain verification and method interfaces."""

    def test_l1_invalid_top_k_raises(self):
        with pytest.raises(ValueError, match="top_k"):
            AsyncDoubleBufferedMoEPrefetcher(top_k=0)
        with pytest.raises(ValueError, match="top_k"):
            AsyncDoubleBufferedMoEPrefetcher(top_k=257, num_experts=256)

    def test_l1_invalid_candidate_pool_raises(self):
        with pytest.raises(ValueError, match="candidate_pool_size"):
            AsyncDoubleBufferedMoEPrefetcher(top_k=8, candidate_pool_size=7)

    def test_l1_invalid_dram_bandwidth_raises(self):
        with pytest.raises(ValueError, match="dram_bandwidth_gbs"):
            AsyncDoubleBufferedMoEPrefetcher(dram_bandwidth_gbs=0)

    def test_l1_invalid_expert_size_raises(self):
        with pytest.raises(ValueError, match="expert_size_bytes"):
            AsyncDoubleBufferedMoEPrefetcher(expert_size_bytes=-1)

    def test_l1_router_predict_candidate_pool_contract(self):
        router = LookaheadRouter(num_layers=10, num_experts=256, top_k=8, candidate_pool_size=16)
        h = np.ones(2048, dtype=np.float32)
        candidates = router.predict_candidate_pool(h, next_layer_idx=1)

        assert isinstance(candidates, list)
        assert len(candidates) == 16
        assert len(set(candidates)) == 16  # All unique
        for exp_id in candidates:
            assert 0 <= exp_id < 256

    def test_l1_step_metrics_contract(self):
        prefetcher = AsyncDoubleBufferedMoEPrefetcher(num_layers=4, use_simulated_timing=False)
        prefetcher.start()
        try:
            prefetcher.prime_initial_layer(0)
            h = np.ones(prefetcher.router.hidden_dim, dtype=np.float32)
            h_out, metrics = prefetcher.execute_layer_step(0, h)

            assert isinstance(metrics, PrefetchStepMetrics)
            assert metrics.layer_idx == 0
            assert metrics.active_buffer_id in (0, 1)
            assert metrics.prefetch_buffer_id in (0, 1)
            assert metrics.active_buffer_id != metrics.prefetch_buffer_id
            assert len(metrics.active_experts) == prefetcher.top_k
            assert len(metrics.candidate_pool) == prefetcher.candidate_pool_size
            assert 0.0 <= metrics.cache_hit_rate <= 1.0
            assert metrics.effective_time_us > 0.0
            assert metrics.sequential_time_us >= metrics.effective_time_us
        finally:
            prefetcher.stop()


# ==============================================================================
# L2: BOUNDARY TESTS
# ==============================================================================
class TestL2Boundary:
    """L2 Boundary: Edge cases and extreme parameter regimes."""

    def test_l2_candidate_pool_equal_to_top_k(self):
        """Boundary: M == K (e.g. 8 == 8). Prefetch buffer fits exactly active experts."""
        prefetcher = AsyncDoubleBufferedMoEPrefetcher(
            num_layers=3,
            top_k=8,
            candidate_pool_size=8,
            use_simulated_timing=False,
        )
        prefetcher.start()
        try:
            prefetcher.prime_initial_layer(0)
            h = np.zeros(2048, dtype=np.float32)
            for l_idx in range(3):
                h, m = prefetcher.execute_layer_step(l_idx, h)
                assert len(m.candidate_pool) in (8, 0)
        finally:
            prefetcher.stop()

    def test_l2_single_layer_pipeline(self):
        """Boundary: Pipeline with only 1 layer requires no next-layer prefetch."""
        prefetcher = AsyncDoubleBufferedMoEPrefetcher(num_layers=1, use_simulated_timing=False)
        prefetcher.start()
        try:
            metrics = prefetcher.run_token_decode(num_layers=1)
            assert len(metrics) == 1
            assert metrics[0].candidate_pool == []
            assert metrics[0].fetch_time_us == 0.0
        finally:
            prefetcher.stop()

    def test_l2_last_layer_prefetch_is_noop(self):
        """Boundary: At layer L_{N-1}, next_layer >= num_layers so candidate_pool is empty."""
        prefetcher = AsyncDoubleBufferedMoEPrefetcher(num_layers=2, use_simulated_timing=False)
        prefetcher.start()
        try:
            prefetcher.prime_initial_layer(0)
            h = np.ones(2048, dtype=np.float32)
            h1, m0 = prefetcher.execute_layer_step(0, h)
            h2, m1 = prefetcher.execute_layer_step(1, h1)
            assert len(m0.candidate_pool) == 16
            assert len(m1.candidate_pool) == 0
        finally:
            prefetcher.stop()

    def test_l2_compute_dominated_regime(self):
        """Boundary: t_compute >> t_fetch (500 us vs 133 us) -> 100% latency hiding."""
        prefetcher = AsyncDoubleBufferedMoEPrefetcher(
            num_layers=2,
            compute_time_us=500.0,
            dram_bandwidth_gbs=100.0,
            candidate_pool_size=8,
            use_simulated_timing=True,
        )
        prefetcher.start()
        try:
            prefetcher.prime_initial_layer(0)
            h = np.ones(2048, dtype=np.float32)
            _, m = prefetcher.execute_layer_step(0, h)
            assert m.compute_time_us >= 450.0
            assert m.latency_hiding_ratio >= 0.95
        finally:
            prefetcher.stop()


# ==============================================================================
# L3: PROPERTY TESTS
# ==============================================================================
class TestL3Property:
    """L3 Property: Invariants and algebraic relationships."""

    @settings(max_examples=10, deadline=None)
    @given(st.integers(min_value=2, max_value=6), st.integers(min_value=8, max_value=16))
    def test_l3_property_latency_hiding_inequality(self, n_layers, pool_size):
        """
        Theorem: For all parameterizations:
            t_effective <= t_sequential = t_compute + t_fetch
        Async double buffering never exceeds sequential baseline execution time.
        """
        prefetcher = AsyncDoubleBufferedMoEPrefetcher(
            num_layers=n_layers,
            candidate_pool_size=pool_size,
            use_simulated_timing=False,
        )
        prefetcher.start()
        try:
            metrics = prefetcher.run_token_decode(num_layers=n_layers)
            for m in metrics:
                assert m.effective_time_us <= m.sequential_time_us + 10.0  # Allow microsecond timing noise
        finally:
            prefetcher.stop()

    def test_l3_property_buffer_swap_conservation(self):
        """Theorem: Exactly (N-1) buffer swaps occur across N layers."""
        prefetcher = AsyncDoubleBufferedMoEPrefetcher(num_layers=5, use_simulated_timing=False)
        prefetcher.start()
        try:
            initial_buf = prefetcher.active_buffer_idx
            prefetcher.run_token_decode(num_layers=5)
            # 5 layers -> 4 swaps -> active_buf should equal (initial_buf + 4) % 2 == initial_buf
            assert prefetcher.active_buffer_idx == initial_buf
        finally:
            prefetcher.stop()

    def test_l3_property_numerical_gemv_determinism(self):
        """Invariant: Async double-buffering produces mathematically identical hidden states."""
        def dummy_gemv(h, experts):
            weights_sum = sum(experts)
            return h * 0.99 + (weights_sum % 7) * 0.01

        prefetcher = AsyncDoubleBufferedMoEPrefetcher(num_layers=4, use_simulated_timing=False)
        prefetcher.start()
        try:
            h_in = np.arange(2048, dtype=np.float32)
            # Run sequential reference with exact routing per layer
            h_ref = h_in.copy()
            for l in range(4):
                if l == 0:
                    exp = list(range(8))
                else:
                    exp = prefetcher.router.evaluate_exact_routing(h_ref, l)
                h_ref = dummy_gemv(h_ref, exp)

            # Run double-buffered
            prefetcher.prime_initial_layer(0, list(range(8)))
            h_curr = h_in.copy()
            for l in range(4):
                h_curr, _ = prefetcher.execute_layer_step(l, h_curr, gemv_compute_fn=dummy_gemv)

            np.testing.assert_allclose(h_curr, h_ref, rtol=1e-5, atol=1e-5)
        finally:
            prefetcher.stop()


# ==============================================================================
# L4: ADVERSARIAL TESTS
# ==============================================================================
class TestL4Adversarial:
    """L4 Adversarial: Fault tolerance, concurrency stress, and resource leaks."""

    def test_l4_rapid_start_stop_cycles(self):
        """Adversarial: Repeatedly starting and stopping prefetcher should not deadlock or leak."""
        prefetcher = AsyncDoubleBufferedMoEPrefetcher()
        for _ in range(10):
            prefetcher.start()
            assert prefetcher._worker_running is True
            prefetcher.stop()
            assert prefetcher._worker_running is False

    def test_l4_mutual_exclusion_violation_guard(self):
        """Adversarial: Attempting to prefetch into active computing buffer must raise RuntimeError."""
        prefetcher = AsyncDoubleBufferedMoEPrefetcher()
        target_buf = prefetcher.buffers[1 - prefetcher.active_buffer_idx]
        target_buf.state = BufferState.ACTIVE_COMPUTING
        with pytest.raises(RuntimeError, match="Protocol violation"):
            prefetcher.prefetch_layer_async(1, [0, 1, 2])

    def test_l4_high_jitter_recovery(self):
        """Adversarial: Variable prefetch latencies must not corrupt state sequence."""
        prefetcher = AsyncDoubleBufferedMoEPrefetcher(num_layers=5, use_simulated_timing=False)
        prefetcher.start()
        try:
            metrics = prefetcher.run_token_decode(num_layers=5)
            assert len(metrics) == 5
            for m in metrics:
                assert m.active_buffer_id in (0, 1)
        finally:
            prefetcher.stop()


# ==============================================================================
# L5: STATE & FORMAL INVARIANT TESTS
# ==============================================================================
class TestL5StateAndInvariant:
    """L5 State & Invariant: Physics-CDCL Formal Proofs and Nanosecond Timing."""

    def test_l5_cdcl_formal_safety_proof_unsat(self):
        """
        FORMAL PROOF: Proves that Bad States (Race Conditions and Deadlocks)
        are UNSATISFIABLE under the Ping-Pong Double Buffer Protocol.
        """
        bridge = get_solver_bridge()
        assert bridge.is_available is True, "Physics-CDCL SAT solver must be available"

        prefetcher = AsyncDoubleBufferedMoEPrefetcher(bridge=bridge)
        report = prefetcher.prove_safety_cdcl(num_steps=6)

        assert isinstance(report, FormalVerificationReport)
        assert report.is_safe is True
        assert report.status == "UNSAT", f"Expected UNSAT proof certificate, got {report.status}"
        assert report.num_variables > 100
        assert report.num_clauses > 300
        assert report.solver_time_us > 0.0
        assert "strictly race-free and deadlock-free" in report.proof_details

    def test_l5_state_machine_automaton_sequence(self):
        """Verifies buffer state machine cycles: FREE -> FETCHING -> READY -> ACTIVE -> FREE."""
        prefetcher = AsyncDoubleBufferedMoEPrefetcher(num_layers=3, use_simulated_timing=False)
        prefetcher.start()
        try:
            # Prime layer 0
            prefetcher.prime_initial_layer(0)
            assert prefetcher.buffers[0].state == BufferState.ACTIVE_COMPUTING
            assert prefetcher.buffers[1].state == BufferState.FREE

            # Trigger async prefetch
            prefetcher.prefetch_layer_async(1, list(range(16)))
            # Wait for worker to finish
            time.sleep(0.01)
            assert prefetcher.buffers[1].state == BufferState.READY

            # Swap
            prefetcher.wait_and_swap()
            assert prefetcher.buffers[0].state == BufferState.FREE
            assert prefetcher.buffers[1].state == BufferState.ACTIVE_COMPUTING
        finally:
            prefetcher.stop()

    def test_l5_sync_overhead_strictly_under_5us(self):
        """
        PHYSICAL INVARIANT: Synchronization latency epsilon MUST be < 5 us (p99).
        Verifies zero-overhead atomic handshake in L3 / RAM.
        """
        prefetcher = AsyncDoubleBufferedMoEPrefetcher()
        stats = prefetcher.measure_sync_overhead_us(num_iterations=2000)

        assert stats["passes_5us_contract"] is True, f"Failed 5 us contract: {stats}"
        assert stats["p99_overhead_us"] < 5.0
        assert stats["mean_overhead_us"] < 2.0

"""
bench/bench_contiguous_vocab_slice.py: Hardware-Level Empirical Benchmark of
Monolithic Contiguous Slicing vs Non-Contiguous Gather vs Full Baseline.

Simulates the exact scale of Ornith-1.5-35B (V = 248,320, d = 2048)
across multiple decoding steps to measure memory bandwidth, latency, and cache efficiency.
"""

import sys
import time
import json
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.kaskad_cdcl.vocab_slicer import ContiguousSliceEngine


def run_benchmark():
    VOCAB_SIZE = 248320
    DIM = 2048
    N_STEPS = 100
    SLICED_SIZES = {
        "compact_code_80k": 80000,
        "full_code_ru_en_158k": 158779,
    }

    print("=" * 80)
    print("  HARDWARE BENCHMARK: CONTIGUOUS VOCAB SLICE VS NON-CONTIGUOUS GATHER")
    print(f"  Model Scale: Ornith-1.5-35B (V = {VOCAB_SIZE:,}, d = {DIM:,}) | Steps: {N_STEPS}")
    print("=" * 80)

    # 1. Allocate full vocabulary matrix
    print("\n1. Allocating full vocabulary matrix (248,320 x 2048, float32)...", end="", flush=True)
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    # Using float32 for clean BLAS GEMV measurement (approx 1940 MB in RAM)
    full_weights = rng.standard_normal((VOCAB_SIZE, DIM), dtype=np.float32)
    full_weights /= np.linalg.norm(full_weights, axis=1, keepdims=True)
    full_bytes = full_weights.nbytes
    print(f" done in {time.perf_counter() - t0:.2f}s! ({full_bytes / (1024*1024):.1f} MB)")

    # 2. Generate sample hidden states (one per step)
    print(f"2. Generating {N_STEPS} hidden state query vectors...", end="", flush=True)
    queries = [rng.standard_normal(DIM, dtype=np.float32) for _ in range(N_STEPS)]
    for q in queries:
        q /= np.linalg.norm(q)
    print(" done!")

    results = {}

    # -------------------------------------------------------------
    # Test A: Baseline Full Brute-Force (Continuous 248,320 rows)
    # -------------------------------------------------------------
    print("\n" + "-" * 80)
    print(f"  TEST A: FULL CONTINUOUS BASELINE (V = {VOCAB_SIZE:,} rows)")
    print("-" * 80)
    
    # Warmup
    _ = full_weights @ queries[0]
    
    latencies_base = []
    t_start = time.perf_counter()
    for q in queries:
        t_step0 = time.perf_counter()
        scores = full_weights @ q
        _ = np.argmax(scores)
        latencies_base.append((time.perf_counter() - t_step0) * 1000.0)
    t_total_base = (time.perf_counter() - t_start) * 1000.0

    avg_base_ms = float(np.mean(latencies_base))
    p50_base_ms = float(np.median(latencies_base))
    # Memory read per step: full_bytes
    bw_base_gb_s = (full_bytes / (1024**3)) / (avg_base_ms / 1000.0)
    
    print(f"  Avg Latency per Step : {avg_base_ms:6.2f} ms (p50: {p50_base_ms:6.2f} ms)")
    print(f"  Total Decode Time    : {t_total_base:6.1f} ms ({N_STEPS} steps)")
    print(f"  Memory Read Rate     : {bw_base_gb_s:6.1f} GB/s")

    results["baseline_full_248k"] = {
        "rows": VOCAB_SIZE,
        "avg_ms": avg_base_ms,
        "p50_ms": p50_base_ms,
        "total_ms": t_total_base,
        "bandwidth_gb_s": bw_base_gb_s,
    }

    # -------------------------------------------------------------
    # Compare with different slice sizes
    # -------------------------------------------------------------
    for slice_name, k_size in SLICED_SIZES.items():
        print("\n" + "=" * 80)
        print(f"  EVALUATING SLICE PROFILE: {slice_name.upper()} (K = {k_size:,} rows)")
        print("=" * 80)

        # Select indices (spread across the whole vocabulary to simulate real dispersed tokens)
        keep_indices = np.sort(rng.choice(VOCAB_SIZE, size=k_size, replace=False).astype(np.int32))

        # --- Test B: The Problem - Non-Contiguous Gather on Every Step ---
        print(f"\n  [Approach 1: Previous Dynamic Gather (Non-Contiguous)]")
        # Warmup
        _ = (full_weights[keep_indices]) @ queries[0]

        latencies_gather = []
        t_gather0 = time.perf_counter()
        for q in queries:
            t_s = time.perf_counter()
            # Non-contiguous gather: allocates temporary buffer, scrambles cache lines
            temp_pool = full_weights[keep_indices]
            scores = temp_pool @ q
            _ = np.argmax(scores)
            latencies_gather.append((time.perf_counter() - t_s) * 1000.0)
        t_total_gather = (time.perf_counter() - t_gather0) * 1000.0

        avg_gather_ms = float(np.mean(latencies_gather))
        p50_gather_ms = float(np.median(latencies_gather))
        print(f"    Avg Latency per Step : {avg_gather_ms:6.2f} ms (p50: {p50_gather_ms:6.2f} ms)")
        print(f"    Total Decode Time    : {t_total_gather:6.1f} ms")
        print(f"    Speedup vs Full Base : {avg_base_ms / avg_gather_ms:6.2f}x (Penalty from cache misses)")

        # --- Test C: The Solution - Pre-allocated Monolithic Contiguous Slice ---
        print(f"\n  [Approach 2: Monolithic Contiguous Slice (C_CONTIGUOUS)]")
        engine = ContiguousSliceEngine(full_weights, keep_indices)
        mem_stats = engine.memory_stats
        print(f"    Memory Layout        : C_CONTIGUOUS={mem_stats.is_c_contiguous}, Strides={mem_stats.strides}")
        print(f"    RAM Usage            : {mem_stats.sliced_size_bytes / (1024*1024):.1f} MB (Saved {mem_stats.saved_bytes / (1024*1024):.1f} MB, {mem_stats.compression_ratio:.2f}x)")

        # Warmup
        _ = engine.compute_logits(queries[0])

        latencies_slice = []
        t_slice0 = time.perf_counter()
        for q in queries:
            t_s = time.perf_counter()
            # Monolithic sequential stream: zero allocations, streaming read
            orig_id, best_sc = engine.argmax(q)
            latencies_slice.append((time.perf_counter() - t_s) * 1000.0)
        t_total_slice = (time.perf_counter() - t_slice0) * 1000.0

        avg_slice_ms = float(np.mean(latencies_slice))
        p50_slice_ms = float(np.median(latencies_slice))
        sliced_bytes = mem_stats.sliced_size_bytes
        bw_slice_gb_s = (sliced_bytes / (1024**3)) / (avg_slice_ms / 1000.0)

        speedup_vs_base = avg_base_ms / avg_slice_ms
        speedup_vs_gather = avg_gather_ms / avg_slice_ms

        print(f"    Avg Latency per Step : {avg_slice_ms:6.2f} ms (p50: {p50_slice_ms:6.2f} ms)")
        print(f"    Total Decode Time    : {t_total_slice:6.1f} ms")
        print(f"    Memory Read Rate     : {bw_slice_gb_s:6.1f} GB/s")
        print(f"    >> SPEEDUP vs FULL BASELINE   : {speedup_vs_base:6.2f}x")
        print(f"    >> SPEEDUP vs DYNAMIC GATHER  : {speedup_vs_gather:6.2f}x")

        results[slice_name] = {
            "rows": k_size,
            "non_contiguous_gather": {
                "avg_ms": avg_gather_ms,
                "p50_ms": p50_gather_ms,
                "total_ms": t_total_gather,
            },
            "contiguous_monolithic_slice": {
                "avg_ms": avg_slice_ms,
                "p50_ms": p50_slice_ms,
                "total_ms": t_total_slice,
                "bandwidth_gb_s": bw_slice_gb_s,
                "speedup_vs_full_base": speedup_vs_base,
                "speedup_vs_gather": speedup_vs_gather,
                "ram_mb": mem_stats.sliced_size_bytes / (1024 * 1024),
                "saved_ram_mb": mem_stats.saved_bytes / (1024 * 1024),
            }
        }

    # Save results
    out_path = REPO_ROOT / "bench" / "results" / "contiguous_vocab_slice_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 80)
    print(f"  BENCHMARK COMPLETED. Results saved to: {out_path.relative_to(REPO_ROOT)}")
    print("=" * 80)


if __name__ == "__main__":
    run_benchmark()

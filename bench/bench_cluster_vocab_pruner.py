"""
bench/bench_cluster_vocab_pruner.py: Real-Scale Empirical Benchmark of Spherical Voronoi Cluster Pruner.
Evaluates on full Ornith-1.5-35B dimensions:
V = 248,320 tokens
d = 2,048
"""

import sys
import time
import json
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.kaskad_cdcl.cluster_vocab_pruner import ClusterVocabPruner, ClusterPruneResult


def main():
    VOCAB_SIZE = 248320
    DIM = 2048
    N_CLUSTERS = 256
    N_QUERIES = 50

    print("=" * 75)
    print("  EMPIRICAL BENCHMARK: CLUSTER VOCAB PRUNER (V = 248,320, d = 2048)")
    print("=" * 75)

    print("\n1. Generating realistic clustered vocabulary matrix (248320, 2048)...", end="", flush=True)
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    # Simulate semantic structure via 64 latent basis vectors
    n_latent = 64
    latent_basis = rng.standard_normal((n_latent, DIM), dtype=np.float32)
    latent_weights = rng.standard_normal((VOCAB_SIZE, n_latent), dtype=np.float32)
    vocab_weights = latent_weights @ latent_basis + rng.standard_normal((VOCAB_SIZE, DIM), dtype=np.float32) * 0.15
    vocab_weights /= np.linalg.norm(vocab_weights, axis=1, keepdims=True)
    raw_size_mb = vocab_weights.nbytes / 1048576.0
    print(f" done in {time.perf_counter() - t0:.2f}s! (Size: {raw_size_mb:.1f} MB)")

    print(f"\n2. Fitting {N_CLUSTERS} spherical centroids via MiniBatchKMeans...", end="", flush=True)
    pruner = ClusterVocabPruner(dim=DIM, n_clusters=N_CLUSTERS, random_state=42)
    fit_time = pruner.fit(vocab_weights, batch_size=8192, max_iter=15)
    centroids_size_mb = pruner.centroids.nbytes / 1048576.0
    print(f" done in {fit_time:.2f}s!")
    print(f"  -> Centroids matrix size:  {centroids_size_mb:.2f} MB (Fits entirely in L2/L3 Cache!)")

    # Generate 50 test queries with realistic noise
    test_indices = rng.integers(0, VOCAB_SIZE, size=N_QUERIES)
    queries = []
    for idx in test_indices:
        q = vocab_weights[idx] + rng.standard_normal(DIM, dtype=np.float32) * 0.15
        q /= np.linalg.norm(q)
        queries.append((idx, q))

    # Evaluate for various n_probe levels
    results = {}
    for n_probe in [4, 8, 12, 16]:
        print("\n" + "-" * 75)
        print(f"  EVALUATING N_PROBE = {n_probe} CLUSTERS (OUT OF {N_CLUSTERS})")
        print("-" * 75)

        filter_times = []
        two_stage_times = []
        base_times = []
        candidate_sizes = []
        recall_hits = 0

        for target_idx, q in queries:
            # Baseline Full Dot Product
            t_b0 = time.perf_counter()
            full_scores = vocab_weights @ q
            true_argmax = int(np.argmax(full_scores))
            t_base = (time.perf_counter() - t_b0) * 1000.0  # ms
            base_times.append(t_base)

            # Two-Stage Cluster Pruner
            res: ClusterPruneResult = pruner.prune_and_score(
                q, vocab_weights, n_probe=n_probe, compute_ground_truth=False
            )
            two_stage_times.append(res.total_time_us / 1000.0)  # ms
            filter_times.append(res.filter_time_us / 1000.0)    # ms
            candidate_sizes.append(res.n_candidates)

            if true_argmax in res.candidate_tokens:
                recall_hits += 1

        recall_pct = (recall_hits / N_QUERIES) * 100.0
        avg_cand = np.mean(candidate_sizes)
        avg_pruned_pct = (1.0 - avg_cand / VOCAB_SIZE) * 100.0
        avg_filter_ms = np.mean(filter_times)
        avg_two_stage_ms = np.mean(two_stage_times)
        avg_base_ms = np.mean(base_times)
        speedup = avg_base_ms / max(1e-4, avg_two_stage_ms)

        print(f"  Recall@{n_probe}:                 {recall_pct:.1f}% (Preservation of true best token)")
        print(f"  Average Candidate Pool:     {avg_cand:.0f} / {VOCAB_SIZE:,} tokens")
        print(f"  Vocabulary Pruned:          {avg_pruned_pct:.2f}% of full vocabulary eliminated!")
        print(f"  Centroid Filter Latency:    {avg_filter_ms:.3f} ms ({avg_filter_ms * 1000:.1f} us)")
        print(f"  Two-Stage Total Latency:    {avg_two_stage_ms:.3f} ms (vs {avg_base_ms:.3f} ms brute-force)")
        print(f"  Final Layer Speedup:        x{speedup:.2f} FASTER")

        results[f"probe_{n_probe}"] = {
            "n_probe": n_probe,
            "recall_pct": recall_pct,
            "avg_candidates": avg_cand,
            "pruned_pct": avg_pruned_pct,
            "filter_latency_ms": avg_filter_ms,
            "two_stage_latency_ms": avg_two_stage_ms,
            "base_latency_ms": avg_base_ms,
            "speedup": speedup,
        }

    # Save artifact
    out_file = REPO_ROOT / "bench" / "results" / "cluster_vocab_pruner_benchmark.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[OK] Benchmark metrics saved to: {out_file}")


if __name__ == "__main__":
    main()

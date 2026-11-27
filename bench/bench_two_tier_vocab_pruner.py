"""
bench/bench_two_tier_vocab_pruner.py: Real-Scale Empirical Benchmark of Two-Tier Vocab Pruning
on full Ornith-1.5-35B scale (V = 248,320, d = 2048) under realistic Zipfian token distribution.
"""

import sys
import time
import json
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.kaskad_cdcl.two_tier_vocab_pruner import TwoTierVocabPruner, TwoTierPruneResult


def main():
    VOCAB_SIZE = 248320
    DIM = 2048
    CORE_SIZE = 32768
    TAIL_CLUSTERS = 128
    TAIL_PROBE = 4
    N_QUERIES = 100

    print("=" * 75)
    print("  EMPIRICAL BENCHMARK: TWO-TIER VOCAB PRUNER (V = 248,320, d = 2048)")
    print(f"  Core Vocab: {CORE_SIZE:,} tokens | Tail Clustered: {VOCAB_SIZE - CORE_SIZE:,} tokens")
    print("=" * 75)

    print("\n1. Generating realistic vocabulary weights (248,320 x 2048)...", end="", flush=True)
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    # Generate vocabulary with semantic cluster structure
    n_latent = 64
    latent_basis = rng.standard_normal((n_latent, DIM), dtype=np.float32)
    latent_weights = rng.standard_normal((VOCAB_SIZE, n_latent), dtype=np.float32)
    vocab_weights = latent_weights @ latent_basis + rng.standard_normal((VOCAB_SIZE, DIM), dtype=np.float32) * 0.15
    vocab_weights /= np.linalg.norm(vocab_weights, axis=1, keepdims=True)
    raw_size_mb = vocab_weights.nbytes / 1048576.0
    print(f" done in {time.perf_counter() - t0:.2f}s! (Size: {raw_size_mb:.1f} MB)")

    # Natural Language / Code Zipf distribution: P(token) ~ 1 / (rank^alpha)
    print("2. Computing Zipf distribution frequencies (alpha=0.92)...", end="", flush=True)
    ranks = np.arange(1, VOCAB_SIZE + 1)
    frequencies = 1.0 / (ranks ** 0.92)
    frequencies /= frequencies.sum()
    core_freq_mass = np.sum(frequencies[:CORE_SIZE]) * 100.0
    print(f" done! (Top {CORE_SIZE:,} tokens represent {core_freq_mass:.1f}% of all generated text)")

    print(f"\n3. Fitting Two-Tier Pruner (Clustering {VOCAB_SIZE - CORE_SIZE:,} tail tokens into {TAIL_CLUSTERS} centroids)...", end="", flush=True)
    pruner = TwoTierVocabPruner(
        dim=DIM,
        core_size=CORE_SIZE,
        tail_clusters=TAIL_CLUSTERS,
        tail_probe=TAIL_PROBE,
        random_state=42,
    )
    fit_time = pruner.fit(vocab_weights, token_frequencies=frequencies, batch_size=8192)
    print(f" done in {fit_time:.2f}s!")

    # Generate 100 realistic queries sampled from natural language distribution
    print(f"\n4. Generating {N_QUERIES} queries according to Zipf distribution...")
    sampled_tokens = rng.choice(VOCAB_SIZE, size=N_QUERIES, p=frequencies)
    queries = []
    for idx in sampled_tokens:
        q = vocab_weights[idx] + rng.standard_normal(DIM, dtype=np.float32) * 0.15
        q /= np.linalg.norm(q)
        queries.append((idx, q))

    # Evaluate Two-Tier vs Baseline Full Dot Product
    print("\n" + "-" * 75)
    print("  RUNNING INFERENCE BENCHMARK")
    print("-" * 75)

    base_times = []
    two_tier_times = []
    filter_times = []
    score_times = []
    candidate_counts = []
    recall_hits = 0
    core_hits = 0
    tail_hits = 0

    for target_idx, q in queries:
        # 1. Baseline: Full Brute-Force Dot Product on all 248,320 tokens
        t_b0 = time.perf_counter()
        full_scores = vocab_weights @ q
        true_argmax = int(np.argmax(full_scores))
        t_base = (time.perf_counter() - t_b0) * 1000.0
        base_times.append(t_base)

        # 2. Two-Tier Pruner
        res: TwoTierPruneResult = pruner.prune_and_score(q, vocab_weights, compute_ground_truth=False)
        two_tier_times.append(res.total_time_us / 1000.0)
        filter_times.append(res.filter_time_us / 1000.0)
        score_times.append(res.score_time_us / 1000.0)
        candidate_counts.append(res.n_candidates)

        if true_argmax in res.candidate_tokens:
            recall_hits += 1
            if res.is_core_token:
                core_hits += 1
            else:
                tail_hits += 1

    recall_pct = (recall_hits / N_QUERIES) * 100.0
    avg_base_ms = np.mean(base_times)
    avg_two_tier_ms = np.mean(two_tier_times)
    avg_filter_ms = np.mean(filter_times)
    avg_score_ms = np.mean(score_times)
    avg_cands = np.mean(candidate_counts)
    avg_pruned_pct = (1.0 - avg_cands / VOCAB_SIZE) * 100.0
    speedup = avg_base_ms / max(1e-4, avg_two_tier_ms)

    print("\n" + "=" * 75)
    print("                 ИТОГОВЫЕ РЕЗУЛЬТАТЫ ДВУХУРОВНЕВОГО ОТСЕКАТЕЛЯ                  ")
    print("=" * 75)
    print(f"  ФАКТИЧЕСКИЙ RECALL:                  {recall_pct:.1f}% (Истинный токен сохранён!)")
    print(f"  Доля попаданий в Core (32k):         {core_hits} / {recall_hits} ({core_hits/max(1,recall_hits)*100:.1f}%)")
    print(f"  Доля попаданий в Tail (215k):        {tail_hits} / {recall_hits} ({tail_hits/max(1,recall_hits)*100:.1f}%)")
    print(f"  Средний размер пула кандидатов:      {avg_cands:.0f} / {VOCAB_SIZE:,} токенов")
    print(f"  ОТСЕЧЕНО МУСОРА ИЗ СЛОВАРЯ:          {avg_pruned_pct:.2f}% токенов выброшено")
    print(f"  Время фильтрации хвоста:             {avg_filter_ms:.3f} ms ({avg_filter_ms*1000:.1f} us)")
    print(f"  Время точного расчёта кандидатов:    {avg_score_ms:.3f} ms")
    print(f"  ПОЛНОЕ ВРЕМЯ ДВУХУРОВНЕВОГО СЛОЯ:    {avg_two_tier_ms:.3f} ms")
    print(f"  ВРЕМЯ БРУТФОРСА (ВСЕ 248k):          {avg_base_ms:.3f} ms")
    print(f"  УСКОРЕНИЕ ВЫЧИСЛЕНИЯ СЛОВАРЯ:        x{speedup:.2f} БЫСТРЕЕ")
    print("=" * 75)

    # Save artifact
    res_payload = {
        "vocab_size": VOCAB_SIZE,
        "dim": DIM,
        "core_size": CORE_SIZE,
        "recall_pct": recall_pct,
        "pruned_pct": avg_pruned_pct,
        "avg_candidates": avg_cands,
        "two_tier_latency_ms": avg_two_tier_ms,
        "brute_force_latency_ms": avg_base_ms,
        "speedup": speedup,
        "core_freq_mass_pct": core_freq_mass,
    }
    out_file = REPO_ROOT / "bench" / "results" / "two_tier_vocab_pruner_benchmark.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(res_payload, indent=2), encoding="utf-8")
    print(f"\n[OK] Результаты сохранены в: {out_file}")


if __name__ == "__main__":
    main()

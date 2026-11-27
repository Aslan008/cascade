"""
Unit tests for TwoTierVocabPruner (Core 32k + Cluster Tail).
"""

import numpy as np
import pytest
from src.kaskad_cdcl.two_tier_vocab_pruner import TwoTierVocabPruner, TwoTierPruneResult


def test_two_tier_pruner_basic():
    vocab_size = 5000
    core_size = 1000
    dim = 64
    pruner = TwoTierVocabPruner(dim=dim, core_size=core_size, tail_clusters=16, tail_probe=2)

    rng = np.random.default_rng(42)
    vocab_weights = rng.standard_normal((vocab_size, dim), dtype=np.float32)
    vocab_weights /= np.linalg.norm(vocab_weights, axis=1, keepdims=True)

    pruner.fit(vocab_weights)

    assert len(pruner.core_indices) == core_size
    assert pruner.tail_pruner is not None
    assert pruner.tail_pruner.vocab_size == vocab_size - core_size

    # Query
    q = vocab_weights[10]  # inside core
    cands, _ = pruner.prune_candidates(q)

    # All core tokens must be present
    assert np.isin(pruner.core_indices, cands).all()
    assert 10 in cands


def test_two_tier_pruner_zipf_high_recall():
    vocab_size = 10000
    core_size = 2000
    dim = 64
    pruner = TwoTierVocabPruner(dim=dim, core_size=core_size, tail_clusters=32, tail_probe=4, random_state=42)

    rng = np.random.default_rng(42)
    vocab_weights = rng.standard_normal((vocab_size, dim), dtype=np.float32)
    vocab_weights /= np.linalg.norm(vocab_weights, axis=1, keepdims=True)

    # Realistic Zipf frequency: token frequency ~ 1 / (rank + 1)
    ranks = np.arange(1, vocab_size + 1)
    frequencies = 1.0 / (ranks ** 0.9)
    frequencies /= frequencies.sum()

    pruner.fit(vocab_weights, token_frequencies=frequencies)

    # Simulate queries sampled according to natural language token distribution
    n_queries = 100
    sampled_target_tokens = rng.choice(vocab_size, size=n_queries, p=frequencies)

    hits = 0
    for target_token in sampled_target_tokens:
        q = vocab_weights[target_token] + rng.standard_normal(dim, dtype=np.float32) * 0.1
        q /= np.linalg.norm(q)

        res: TwoTierPruneResult = pruner.prune_and_score(q, vocab_weights, compute_ground_truth=True)
        if res.recall_hit:
            hits += 1

    recall = (hits / n_queries) * 100.0
    print(f"\nTwo-Tier Zipf Recall: {recall:.1f}%")
    # Natural language Zipf distribution with Core Head guarantees >=95% Recall!
    assert recall >= 95.0, f"Expected Recall >= 95%, got {recall}%"

"""
Unit tests for ClusterVocabPruner (Spherical Voronoi Semantic Vocab Pruning).
"""

import numpy as np
import pytest
from pathlib import Path
from src.kaskad_cdcl.cluster_vocab_pruner import ClusterVocabPruner, ClusterPruneResult


def test_cluster_pruner_fit_and_structure(tmp_path):
    vocab_size = 5000
    dim = 128
    n_clusters = 32
    pruner = ClusterVocabPruner(dim=dim, n_clusters=n_clusters, n_probe=4)

    rng = np.random.default_rng(42)
    vocab_weights = rng.standard_normal((vocab_size, dim), dtype=np.float32)
    fit_time = pruner.fit(vocab_weights, batch_size=1024)

    assert fit_time > 0.0
    assert pruner.centroids.shape == (n_clusters, dim)
    assert len(pruner.cluster_index) == n_clusters
    # Check that all tokens are accounted for across all clusters
    total_indexed = sum(len(indices) for indices in pruner.cluster_index.values())
    assert total_indexed == vocab_size

    # Test serialization
    save_file = tmp_path / "test_cluster_index.pkl"
    pruner.save(save_file)
    assert save_file.exists()

    loaded_pruner = ClusterVocabPruner(dim=dim)
    loaded_pruner.load(save_file)
    assert loaded_pruner.vocab_size == vocab_size
    assert loaded_pruner.centroids.shape == (n_clusters, dim)


def test_cluster_pruner_high_recall():
    vocab_size = 8000
    dim = 128
    n_clusters = 64
    n_probe = 8
    pruner = ClusterVocabPruner(dim=dim, n_clusters=n_clusters, n_probe=n_probe, random_state=42)

    rng = np.random.default_rng(42)
    # Generate clustered embeddings
    latent = rng.standard_normal((vocab_size, 16), dtype=np.float32)
    mixing = rng.standard_normal((16, dim), dtype=np.float32)
    vocab_weights = latent @ mixing + rng.standard_normal((vocab_size, dim), dtype=np.float32) * 0.1
    vocab_weights /= np.linalg.norm(vocab_weights, axis=1, keepdims=True)

    pruner.fit(vocab_weights, batch_size=2048)

    # Test 50 queries
    hits = 0
    n_queries = 50
    for _ in range(n_queries):
        idx = rng.integers(0, vocab_size)
        q = vocab_weights[idx] + rng.standard_normal(dim, dtype=np.float32) * 0.1
        q /= np.linalg.norm(q)

        res: ClusterPruneResult = pruner.prune_and_score(
            q, vocab_weights, compute_ground_truth=True
        )

        assert res.pruned_ratio_pct > 80.0  # At least 80% pruned
        assert res.filter_time_us > 0.0
        assert res.score_time_us > 0.0
        if res.recall_hit:
            hits += 1

    recall = (hits / n_queries) * 100.0
    # Spherical Voronoi clustering on correlated embeddings achieves >=90% Recall
    assert recall >= 90.0, f"Recall was {recall}%, expected >= 90%"

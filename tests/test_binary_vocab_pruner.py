"""
Unit tests for BinaryVocabPruner (128/256-bit Hamming Vocab Filtering).
"""

import numpy as np
import pytest
from src.kaskad_cdcl.binary_vocab_pruner import BinaryVocabPruner, PrunedScoreResult


def test_pruner_initialization():
    pruner = BinaryVocabPruner(dim=128, n_bits=128, seed=42)
    assert pruner.projection_matrix.shape == (128, 128)
    assert pruner.n_uint64 == 2


def test_pruner_indexing_and_memory():
    vocab_size = 1000
    dim = 256
    n_bits = 128
    pruner = BinaryVocabPruner(dim=dim, n_bits=n_bits)

    vocab_weights = np.random.randn(vocab_size, dim).astype(np.float32)
    pruner.index_vocab(vocab_weights)

    assert pruner.vocab_size == vocab_size
    assert pruner.vocab_packed_bits is not None
    assert pruner.vocab_packed_bits.shape == (vocab_size, 2)
    assert pruner.vocab_packed_bits.dtype == np.uint64


def test_pruner_exact_match_retrieval():
    vocab_size = 500
    dim = 64
    pruner = BinaryVocabPruner(dim=dim, n_bits=128, seed=42)

    vocab_weights = np.random.randn(vocab_size, dim).astype(np.float32)
    # Normalize
    vocab_weights /= np.linalg.norm(vocab_weights, axis=1, keepdims=True)
    pruner.index_vocab(vocab_weights)

    # Query with exactly token 42
    target_idx = 42
    h = vocab_weights[target_idx] + np.random.randn(dim) * 0.01  # small noise

    candidates, dt_us = pruner.filter_candidates(h, top_k=10)

    assert len(candidates) == 10
    assert target_idx in candidates, f"Target token {target_idx} not found in Top-10 candidates!"
    assert dt_us > 0.0


def test_pruner_two_stage_scoring_recall():
    vocab_size = 2000
    dim = 128
    pruner = BinaryVocabPruner(dim=dim, n_bits=256, seed=123)

    vocab_weights = np.random.randn(vocab_size, dim).astype(np.float32)
    vocab_weights /= np.linalg.norm(vocab_weights, axis=1, keepdims=True)
    pruner.index_vocab(vocab_weights)

    # Random query vector
    h = np.random.randn(dim).astype(np.float32)
    h /= np.linalg.norm(h)

    res: PrunedScoreResult = pruner.prune_and_score(
        h, vocab_weights, top_k=64, compute_ground_truth=True
    )

    assert res.best_token in res.candidate_tokens
    assert res.true_best_token is not None
    assert res.filter_time_us > 0.0
    assert res.total_time_us > 0.0

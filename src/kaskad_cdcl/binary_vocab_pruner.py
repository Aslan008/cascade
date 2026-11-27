"""
binary_vocab_pruner.py: 128/256-bit Random Hyperplane LSH & Hamming Pruner
for Massive LLM Vocabularies (e.g. Ornith-1.5-35B with 248,320 tokens).

Solves the memory-bandwidth bottleneck of full lm_head matrix multiplication by
compressing the 248k vocabulary into a ~3.9 MB bit-matrix that fits entirely
in CPU L3 cache, filtering out 99.9% of tokens in microseconds.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np


@dataclass
class PrunedScoreResult:
    best_token: int
    best_score: float
    candidate_tokens: np.ndarray
    candidate_scores: np.ndarray
    filter_time_us: float
    score_time_us: float
    total_time_us: float
    true_best_token: Optional[int] = None
    recall_hit: Optional[bool] = None


class BinaryVocabPruner:
    """
    Two-stage vocabulary pruner:
    Stage 1: 128/256-bit Sign Hyperplane Projection + Hardware POPCNT Hamming distance.
    Stage 2: Exact dot-product evaluation on only Top-K candidates (e.g. K=64 or 128).
    """

    def __init__(
        self,
        dim: int = 2048,
        n_bits: int = 128,
        seed: int = 42,
    ):
        assert n_bits in (64, 128, 256, 512), f"n_bits must be a multiple of 64, got {n_bits}"
        self.dim = dim
        self.n_bits = n_bits
        self.n_uint64 = n_bits // 64
        self.seed = seed

        # Generate orthogonalized random projection hyperplanes
        rng = np.random.default_rng(seed)
        gaussian_matrix = rng.standard_normal((dim, n_bits), dtype=np.float32)
        # QR decomposition to make hyperplanes mutually orthogonal
        q, _ = np.linalg.qr(gaussian_matrix, mode="reduced")
        self.projection_matrix: np.ndarray = q.astype(np.float32)  # (dim, n_bits)

        self.vocab_size: int = 0
        self.vocab_packed_bits: Optional[np.ndarray] = None  # (vocab_size, n_uint64) uint64

    def index_vocab(self, vocab_weights: np.ndarray) -> None:
        """
        Compresses full vocabulary embedding matrix W (V, dim) into bit signatures.
        Memory: V * (n_bits / 8) bytes. (For 248,320 words and 128 bits = 3.97 MB).
        """
        assert vocab_weights.shape[1] == self.dim, (
            f"Expected dim {self.dim}, got {vocab_weights.shape[1]}"
        )
        self.vocab_size = vocab_weights.shape[0]

        # 1. Project vocabulary into hyperplane space: (V, n_bits)
        projections = vocab_weights @ self.projection_matrix

        # 2. Extract signs: 1 if >= 0 else 0
        sign_bits = (projections >= 0).astype(bool)

        # 3. Pack into uint64 words for ultra-fast SIMD bitwise POPCNT
        # np.packbits packs along axis in uint8, then view as uint64
        packed_bytes = np.packbits(sign_bits, axis=1, bitorder="little")
        # Ensure byte count is divisible by 8 for uint64 view
        pad_cols = (8 - (packed_bytes.shape[1] % 8)) % 8
        if pad_cols > 0:
            packed_bytes = np.pad(packed_bytes, ((0, 0), (0, pad_cols)), mode="constant")

        self.vocab_packed_bits = packed_bytes.view(np.uint64)[:, :self.n_uint64]

    def filter_candidates(self, h: np.ndarray, top_k: int = 64) -> Tuple[np.ndarray, float]:
        """
        Given hidden state vector h (dim,), filters vocabulary to Top-K candidates
        with the smallest Hamming distance.
        Returns:
            (candidate_indices, filter_time_us)
        """
        if self.vocab_packed_bits is None:
            raise RuntimeError("Vocabulary has not been indexed. Call index_vocab() first.")

        t0 = time.perf_counter()

        # 1. Project query vector h: (n_bits,)
        query_proj = h @ self.projection_matrix
        query_bits = (query_proj >= 0).astype(bool)
        query_packed_bytes = np.packbits(query_bits, bitorder="little")
        pad = (8 - (len(query_packed_bytes) % 8)) % 8
        if pad > 0:
            query_packed_bytes = np.pad(query_packed_bytes, (0, pad), mode="constant")
        query_packed = query_packed_bytes.view(np.uint64)[:self.n_uint64]

        # 2. Bitwise XOR + Hardware POPCNT
        # vocab_packed_bits is (V, n_uint64), query_packed is (n_uint64,)
        xor_result = np.bitwise_xor(self.vocab_packed_bits, query_packed)
        # Using numpy.bitwise_count (available in NumPy >= 2.0, compiles to CPU POPCNT)
        hamming_distances = np.bitwise_count(xor_result).sum(axis=1)

        # 3. Fast Top-K selection via quick-partition (O(V) average)
        if top_k >= self.vocab_size:
            candidates = np.arange(self.vocab_size)
        else:
            candidates = np.argpartition(hamming_distances, top_k)[:top_k]

        dt_us = (time.perf_counter() - t0) * 1e6
        return candidates, dt_us

    def prune_and_score(
        self,
        h: np.ndarray,
        vocab_weights: np.ndarray,
        top_k: int = 64,
        compute_ground_truth: bool = False,
    ) -> PrunedScoreResult:
        """
        Full two-stage decode step:
        Stage 1: Binary Pruning (L3 Cache, POPCNT) -> Top-K candidates.
        Stage 2: Exact Dot Product on only Top-K candidates.
        """
        t_start = time.perf_counter()

        # Stage 1: Filter
        candidates, filter_time_us = self.filter_candidates(h, top_k=top_k)

        # Stage 2: Exact dot product on Top-K only
        t_score0 = time.perf_counter()
        candidate_weights = vocab_weights[candidates]  # (top_k, dim)
        candidate_scores = candidate_weights @ h      # (top_k,)
        best_cand_idx = int(np.argmax(candidate_scores))
        best_token = int(candidates[best_cand_idx])
        best_score = float(candidate_scores[best_cand_idx])
        score_time_us = (time.perf_counter() - t_score0) * 1e6

        total_time_us = (time.perf_counter() - t_start) * 1e6

        # Optional validation
        true_best_token = None
        recall_hit = None
        if compute_ground_truth:
            all_scores = vocab_weights @ h
            true_best_token = int(np.argmax(all_scores))
            recall_hit = bool(true_best_token in candidates)

        return PrunedScoreResult(
            best_token=best_token,
            best_score=best_score,
            candidate_tokens=candidates,
            candidate_scores=candidate_scores,
            filter_time_us=filter_time_us,
            score_time_us=score_time_us,
            total_time_us=total_time_us,
            true_best_token=true_best_token,
            recall_hit=recall_hit,
        )

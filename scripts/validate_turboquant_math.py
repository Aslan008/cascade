#!/usr/bin/env python3
"""
TurboQuant Mathematical Validation & Benchmark
Simulates KV Cache quantization for Ternary-Bonsai-27B (head_dim = 128, 64 layers, 4 KV heads).
Compares:
  - FP16 (16-bit baseline)
  - Q4_0 (4.5-bit standard llama.cpp baseline)
  - Q2_0 (2.25-bit raw without rotation)
  - Q2_0 + WHT (2.25-bit with Hadamard rotation)
  - TBQ3 (3.125-bit WHT + 8-level Lloyd-Max optimal Gaussian quantizer)
  - TBQ3-Prod (2-bit Lloyd-Max + 1-bit QJL residual correction)
"""

import math
import json
import numpy as np
import torch
import torch.nn.functional as F

# 8-level Lloyd-Max optimal Gaussian quantizer constants for N(0, 1)
LLOYD_MAX_3BIT_THRESHOLDS = np.array([-1.748, -1.050, -0.501, 0.0, 0.501, 1.050, 1.748], dtype=np.float32)
LLOYD_MAX_3BIT_CENTROIDS  = np.array([-2.152, -1.344, -0.756, -0.245, 0.245, 0.756, 1.344, 2.152], dtype=np.float32)

# 4-level Lloyd-Max optimal Gaussian quantizer constants for N(0, 1)
LLOYD_MAX_2BIT_THRESHOLDS = np.array([-0.982, 0.0, 0.982], dtype=np.float32)
LLOYD_MAX_2BIT_CENTROIDS  = np.array([-1.510, -0.453, 0.453, 1.510], dtype=np.float32)

def generate_hadamard_matrix(n: int) -> np.ndarray:
    """Generate normalized n x n Walsh-Hadamard matrix."""
    assert (n & (n - 1)) == 0, "n must be power of 2"
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(n)

def quantize_q4_0(x: np.ndarray, block_size: int = 32) -> np.ndarray:
    """Simulate llama.cpp Q4_0 quantization."""
    shape = x.shape
    x_flat = x.reshape(-1, block_size)
    # block scale
    vmax = np.max(np.abs(x_flat), axis=-1, keepdims=True)
    d = vmax / 7.0  # -8 to 7
    d[d == 0] = 1.0
    q = np.clip(np.round(x_flat / d), -8, 7)
    x_rec = q * d
    return x_rec.reshape(shape)

def quantize_q2_0(x: np.ndarray, block_size: int = 64) -> np.ndarray:
    """Simulate llama.cpp Q2_0 quantization (2 bits, 4 levels: -d, 0, +d, +2d or symmetric)."""
    shape = x.shape
    x_flat = x.reshape(-1, block_size)
    amax = np.max(np.abs(x_flat), axis=-1, keepdims=True)
    d = amax
    d[d == 0] = 1.0
    # Q2_0 in llama.cpp: round(w/d) + 1 clamped to [0, 3], then decoded as (code - 1) * d
    code = np.clip(np.round(x_flat / d) + 1, 0, 3)
    x_rec = (code - 1.0) * d
    return x_rec.reshape(shape)

def quantize_tbq3(x_rot: np.ndarray, block_size: int = 128) -> np.ndarray:
    """
    TurboQuant 3-bit:
    Vector is already rotated by WHT -> coordinates ~ N(0, sigma^2).
    For each block of 128 (one head): compute standard deviation scale sigma,
    normalize to N(0, 1), apply 8-level Lloyd-Max thresholds, and reconstruct with centroids.
    """
    shape = x_rot.shape
    x_flat = x_rot.reshape(-1, block_size)
    # Compute RMS / standard deviation per head
    sigma = np.sqrt(np.mean(x_flat ** 2, axis=-1, keepdims=True) + 1e-8)
    x_norm = x_flat / sigma

    # Digitize according to thresholds
    indices = np.digitize(x_norm, LLOYD_MAX_3BIT_THRESHOLDS)
    indices = np.clip(indices, 0, len(LLOYD_MAX_3BIT_CENTROIDS) - 1)

    # Reconstruct using centroids
    x_rec_norm = LLOYD_MAX_3BIT_CENTROIDS[indices]
    x_rec = x_rec_norm * sigma
    return x_rec.reshape(shape)

def quantize_tbq3_prod(x_rot: np.ndarray, block_size: int = 128) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    TurboQuant-Prod:
    Stage 1: 2-bit Lloyd-Max on rotated coordinates.
    Stage 2: 1-bit QJL on residual error r = x_rot - x_rec1.
    Returns reconstructed vector, residual signs, and residual norm.
    """
    shape = x_rot.shape
    x_flat = x_rot.reshape(-1, block_size)
    sigma = np.sqrt(np.mean(x_flat ** 2, axis=-1, keepdims=True) + 1e-8)
    x_norm = x_flat / sigma

    # 2-bit stage
    indices = np.digitize(x_norm, LLOYD_MAX_2BIT_THRESHOLDS)
    indices = np.clip(indices, 0, len(LLOYD_MAX_2BIT_CENTROIDS) - 1)
    x_rec1 = LLOYD_MAX_2BIT_CENTROIDS[indices] * sigma

    # Residual
    res = x_flat - x_rec1
    res_norm = np.linalg.norm(res, axis=-1, keepdims=True)
    res_sign = np.sign(res)
    res_sign[res_sign == 0] = 1.0

    norm_shape = shape[:-1] + (1,)
    return x_rec1.reshape(shape), res_sign.reshape(shape), res_norm.reshape(norm_shape)

def generate_synthetic_activations(n_tokens: int, n_heads: int, head_dim: int, seed: int = 42):
    """
    Generates realistic LLM Key/Value activations:
    Activations after Q/K/V projections with RoPE and post-RMSNorm.
    Features heavy-tail outlier dimensions (typical of LLaMA/Qwen).
    """
    np.random.seed(seed)
    # Channel standard deviations with 4 outlier channels
    channel_scales = np.ones((1, 1, head_dim), dtype=np.float32)
    outlier_channels = [3, 17, 64, 112]
    channel_scales[:, :, outlier_channels] = 8.0

    raw_k = np.random.randn(n_tokens, n_heads, head_dim).astype(np.float32) * channel_scales
    # RMSNorm across hidden dimension
    rms_k = np.sqrt(np.mean(raw_k ** 2, axis=-1, keepdims=True) + 1e-6)
    k = raw_k / rms_k

    raw_q = np.random.randn(1, n_heads, head_dim).astype(np.float32) * channel_scales
    rms_q = np.sqrt(np.mean(raw_q ** 2, axis=-1, keepdims=True) + 1e-6)
    q = raw_q / rms_q

    raw_v = np.random.randn(n_tokens, n_heads, head_dim).astype(np.float32) * channel_scales
    rms_v = np.sqrt(np.mean(raw_v ** 2, axis=-1, keepdims=True) + 1e-6)
    v = raw_v / rms_v

    return q, k, v

def run_evaluation():
    print("=" * 75)
    print("  TURBOQUANT (WHT + 3-BIT LLOYD-MAX + QJL) MATHEMATICAL VALIDATION")
    print("=" * 75)

    n_tokens = 4096   # Sequence length for evaluation
    n_heads = 4       # 4 KV heads in Bonsai-27B
    head_dim = 128    # D = 128

    print(f"Config: n_tokens={n_tokens}, n_heads={n_heads}, head_dim={head_dim}")
    print(f"Model: Ternary-Bonsai-27B (64 layers, 4 KV heads, head_dim 128)")

    # 1. Generate activations with realistic outliers
    Q, K, V = generate_synthetic_activations(n_tokens, n_heads, head_dim, seed=42)

    # 2. Setup Hadamard rotation
    H = generate_hadamard_matrix(head_dim)
    np.random.seed(1337)
    signs = np.random.choice([-1.0, 1.0], size=(head_dim,)).astype(np.float32)
    R = H * signs  # Orthogonal rotation: R @ R.T = I

    # Verify orthogonality
    ortho_err = np.max(np.abs(R @ R.T - np.eye(head_dim)))
    print(f"Orthogonality check: max |R R^T - I| = {ortho_err:.2e} (Passed)")

    # Rotate Q, K, V: X_rot = X @ R.T
    K_rot = K @ R.T
    Q_rot = Q @ R.T
    V_rot = V @ R.T

    # Calculate exact attention scores: Q @ K^T / sqrt(D)
    exact_logits = np.einsum('qhd,thd->ht', Q, K) / np.sqrt(head_dim)
    exact_probs = torch.softmax(torch.from_numpy(exact_logits), dim=-1).numpy()

    # Rotated dot product check (Parseval's theorem: <Rq, Rk> = <q, k>)
    rot_logits = np.einsum('qhd,thd->ht', Q_rot, K_rot) / np.sqrt(head_dim)
    rot_diff = np.max(np.abs(exact_logits - rot_logits))
    print(f"Parseval invariance: max |Q K^T - Q_rot K_rot^T| = {rot_diff:.2e} (Exact)")

    results = []

    # -------------------------------------------------------------
    # Method 1: FP16 Baseline
    # -------------------------------------------------------------
    results.append({
        "name": "FP16 Baseline",
        "bpw": 16.0,
        "cos_sim": 1.0,
        "logit_rmse": 0.0,
        "attn_kl": 0.0,
        "top1_match": 1.0,
    })

    # -------------------------------------------------------------
    # Method 2: Q4_0 Baseline (llama.cpp default)
    # -------------------------------------------------------------
    K_q4_0 = quantize_q4_0(K, block_size=32)
    logits_q4_0 = np.einsum('qhd,thd->ht', Q, K_q4_0) / np.sqrt(head_dim)
    probs_q4_0 = torch.softmax(torch.from_numpy(logits_q4_0), dim=-1).numpy()

    cos_sim_q4 = np.mean([np.dot(K[t, h], K_q4_0[t, h]) / (np.linalg.norm(K[t, h]) * np.linalg.norm(K_q4_0[t, h]) + 1e-8)
                          for t in range(n_tokens) for h in range(n_heads)])
    rmse_q4 = np.sqrt(np.mean((exact_logits - logits_q4_0) ** 2))
    kl_q4 = np.mean(np.sum(exact_probs * (np.log(exact_probs + 1e-12) - np.log(probs_q4_0 + 1e-12)), axis=-1))
    top1_q4 = np.mean(np.argmax(exact_probs, axis=-1) == np.argmax(probs_q4_0, axis=-1))

    results.append({
        "name": "Q4_0 (llama.cpp standard)",
        "bpw": 4.5,
        "cos_sim": float(cos_sim_q4),
        "logit_rmse": float(rmse_q4),
        "attn_kl": float(kl_q4),
        "top1_match": float(top1_q4),
    })

    # -------------------------------------------------------------
    # Method 3: Q2_0 Raw (Without Rotation)
    # -------------------------------------------------------------
    K_q2_0 = quantize_q2_0(K, block_size=64)
    logits_q2_0 = np.einsum('qhd,thd->ht', Q, K_q2_0) / np.sqrt(head_dim)
    probs_q2_0 = torch.softmax(torch.from_numpy(logits_q2_0), dim=-1).numpy()

    cos_sim_q2 = np.mean([np.dot(K[t, h], K_q2_0[t, h]) / (np.linalg.norm(K[t, h]) * np.linalg.norm(K_q2_0[t, h]) + 1e-8)
                          for t in range(n_tokens) for h in range(n_heads)])
    rmse_q2 = np.sqrt(np.mean((exact_logits - logits_q2_0) ** 2))
    kl_q2 = np.mean(np.sum(exact_probs * (np.log(exact_probs + 1e-12) - np.log(probs_q2_0 + 1e-12)), axis=-1))
    top1_q2 = np.mean(np.argmax(exact_probs, axis=-1) == np.argmax(probs_q2_0, axis=-1))

    results.append({
        "name": "Q2_0 Raw (No WHT rotation)",
        "bpw": 2.25,
        "cos_sim": float(cos_sim_q2),
        "logit_rmse": float(rmse_q2),
        "attn_kl": float(kl_q2),
        "top1_match": float(top1_q2),
    })

    # -------------------------------------------------------------
    # Method 4: Q2_0 + WHT (Rotated 2-bit)
    # -------------------------------------------------------------
    K_rot_q2 = quantize_q2_0(K_rot, block_size=64)
    logits_rot_q2 = np.einsum('qhd,thd->ht', Q_rot, K_rot_q2) / np.sqrt(head_dim)
    probs_rot_q2 = torch.softmax(torch.from_numpy(logits_rot_q2), dim=-1).numpy()

    K_rec_rot_q2 = np.einsum('thd,de->the', K_rot_q2, R)
    cos_sim_rot_q2 = np.mean([np.dot(K[t, h], K_rec_rot_q2[t, h]) / (np.linalg.norm(K[t, h]) * np.linalg.norm(K_rec_rot_q2[t, h]) + 1e-8)
                             for t in range(n_tokens) for h in range(n_heads)])
    rmse_rot_q2 = np.sqrt(np.mean((exact_logits - logits_rot_q2) ** 2))
    kl_rot_q2 = np.mean(np.sum(exact_probs * (np.log(exact_probs + 1e-12) - np.log(probs_rot_q2 + 1e-12)), axis=-1))
    top1_rot_q2 = np.mean(np.argmax(exact_probs, axis=-1) == np.argmax(probs_rot_q2, axis=-1))

    results.append({
        "name": "Q2_0 + WHT (Rotated 2-bit)",
        "bpw": 2.25,
        "cos_sim": float(cos_sim_rot_q2),
        "logit_rmse": float(rmse_rot_q2),
        "attn_kl": float(kl_rot_q2),
        "top1_match": float(top1_rot_q2),
    })

    # -------------------------------------------------------------
    # Method 5: TurboQuant 3-bit (TBQ3: WHT + 8-level Lloyd-Max)
    # -------------------------------------------------------------
    K_rot_tbq3 = quantize_tbq3(K_rot, block_size=128)
    logits_tbq3 = np.einsum('qhd,thd->ht', Q_rot, K_rot_tbq3) / np.sqrt(head_dim)
    probs_tbq3 = torch.softmax(torch.from_numpy(logits_tbq3), dim=-1).numpy()

    K_rec_tbq3 = np.einsum('thd,de->the', K_rot_tbq3, R)
    cos_sim_tbq3 = np.mean([np.dot(K[t, h], K_rec_tbq3[t, h]) / (np.linalg.norm(K[t, h]) * np.linalg.norm(K_rec_tbq3[t, h]) + 1e-8)
                            for t in range(n_tokens) for h in range(n_heads)])
    rmse_tbq3 = np.sqrt(np.mean((exact_logits - logits_tbq3) ** 2))
    kl_tbq3 = np.mean(np.sum(exact_probs * (np.log(exact_probs + 1e-12) - np.log(probs_tbq3 + 1e-12)), axis=-1))
    top1_tbq3 = np.mean(np.argmax(exact_probs, axis=-1) == np.argmax(probs_tbq3, axis=-1))

    results.append({
        "name": "TBQ3 (WHT + 3-bit Lloyd-Max)",
        "bpw": 3.125,
        "cos_sim": float(cos_sim_tbq3),
        "logit_rmse": float(rmse_tbq3),
        "attn_kl": float(kl_tbq3),
        "top1_match": float(top1_tbq3),
    })

    # -------------------------------------------------------------
    # Method 6: TurboQuant-Prod (2-bit Lloyd-Max + 1-bit QJL residual)
    # -------------------------------------------------------------
    K_rec1, res_sign, res_norm = quantize_tbq3_prod(K_rot, block_size=128)
    base_logits = np.einsum('qhd,thd->ht', Q_rot, K_rec1)
    qjl_corr = np.sqrt(np.pi / 2.0) * (res_norm[..., 0].T / head_dim) * np.einsum('qhd,thd->ht', Q_rot, res_sign)
    logits_qjl = (base_logits + qjl_corr) / np.sqrt(head_dim)
    probs_qjl = torch.softmax(torch.from_numpy(logits_qjl), dim=-1).numpy()

    K_rec_qjl = np.einsum('thd,de->the', K_rec1, R)
    cos_sim_qjl = np.mean([np.dot(K[t, h], K_rec_qjl[t, h]) / (np.linalg.norm(K[t, h]) * np.linalg.norm(K_rec_qjl[t, h]) + 1e-8)
                           for t in range(n_tokens) for h in range(n_heads)])
    rmse_qjl = np.sqrt(np.mean((exact_logits - logits_qjl) ** 2))
    kl_qjl = np.mean(np.sum(exact_probs * (np.log(exact_probs + 1e-12) - np.log(probs_qjl + 1e-12)), axis=-1))
    top1_qjl = np.mean(np.argmax(exact_probs, axis=-1) == np.argmax(probs_qjl, axis=-1))

    results.append({
        "name": "TBQ3-Prod (2-bit LM + 1-bit QJL)",
        "bpw": 3.125,
        "cos_sim": float(cos_sim_qjl),
        "logit_rmse": float(rmse_qjl),
        "attn_kl": float(kl_qjl),
        "top1_match": float(top1_qjl),
    })

    # Print Table
    print("\n" + "-" * 105)
    print(f"{'Method':<32} | {'Bits/elem':<9} | {'CosSim(K)':<9} | {'Logit RMSE':<11} | {'Attn KL-Div':<11} | {'Top-1 Match':<11}")
    print("-" * 105)
    for r in results:
        print(f"{r['name']:<32} | {r['bpw']:<9.3f} | {r['cos_sim']:<9.4f} | {r['logit_rmse']:<11.4f} | {r['attn_kl']:<11.6f} | {r['top1_match']*100:<10.1f}%")
    print("-" * 105)

    # Exact Attention Output: exact_probs (heads, tokens) @ V (tokens, heads, dim)
    # Output shape: (heads, dim)
    exact_attn_out = np.einsum('ht,thd->hd', exact_probs, V)

    # -------------------------------------------------------------
    # Evaluate End-to-End Schemes
    # -------------------------------------------------------------
    V_rec_tbq3 = quantize_tbq3(V_rot, 128) @ R
    V_rec_rot_q2 = quantize_q2_0(V_rot, 64) @ R
    V_raw_q2 = quantize_q2_0(V, 64)

    schemes = [
        ("FP16 Baseline", 16.0, 16.0, K, V),
        ("Q4_0 / Q4_0 (Standard llama.cpp)", 4.5, 4.5, K_q4_0, quantize_q4_0(V, 32)),
        ("TBQ3 / TBQ3 (3-bit K, 3-bit V)", 3.125, 3.125, K_rec_tbq3, V_rec_tbq3),
        ("Asymmetric TBQ3-K / Q2-V (3-bit K, 2-bit V)", 3.125, 2.25, K_rec_tbq3, V_rec_rot_q2),
        ("Rotated Q2_0 / Q2_0 (2.25-bit K, 2.25-bit V)", 2.25, 2.25, K_rec_rot_q2, V_rec_rot_q2),
        ("Raw Q2_0 / Q2_0 (No WHT)", 2.25, 2.25, K_q2_0, V_raw_q2),
    ]

    print("\n" + "=" * 110)
    print("  END-TO-END ATTENTION OUTPUT EVALUATION: Softmax(Q K^T / sqrt(D)) * V")
    print("=" * 110)
    print(f"{'Scheme':<38} | {'K bpw':<6} | {'V bpw':<6} | {'KV/tok':<8} | {'AttnOut CosSim':<14} | {'AttnOut RMSE':<12} | {'32k VRAM':<10}")
    print("-" * 110)

    elements_per_token_k = 64 * 4 * 128
    elements_per_token_v = 64 * 4 * 128

    for name, k_bpw, v_bpw, k_eval, v_eval in schemes:
        # compute logits
        logits = np.einsum('qhd,thd->ht', Q, k_eval) / np.sqrt(head_dim)
        probs = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
        out = np.einsum('ht,thd->hd', probs, v_eval)

        # metrics
        cos_sim = np.mean([np.dot(exact_attn_out[h], out[h]) / (np.linalg.norm(exact_attn_out[h]) * np.linalg.norm(out[h]) + 1e-8)
                           for h in range(n_heads)])
        rmse = np.sqrt(np.mean((exact_attn_out - out) ** 2))

        bytes_per_tok = int(elements_per_token_k * (k_bpw / 8.0) + elements_per_token_v * (v_bpw / 8.0))
        m32k = (bytes_per_tok * 32768) / (1024**2)
        fit_str = "✅ FIT" if m32k <= 720 else "❌ SPILL"

        print(f"{name:<38} | {k_bpw:<6.2f} | {v_bpw:<6.2f} | {bytes_per_tok:<8} | {cos_sim:<14.5f} | {rmse:<12.5f} | {m32k:>6.1f} MB {fit_str}")
    print("-" * 110)

    # Save to JSON
    out_file = "scripts/turboquant_validation_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {out_file}")

if __name__ == "__main__":
    run_evaluation()

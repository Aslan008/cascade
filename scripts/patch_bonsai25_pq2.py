#!/usr/bin/env python3
r"""Surgical Weight-Space Programming for Ternary-Bonsai-2.5-27B-PQ2_0-mtp.

Source Model : D:\LLM Models\Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf
Patched Model: D:\LLM Models\Ternary-Bonsai-2.5-27B-PQ2_0-mtp_patched.gguf

Repairs the infinite limit-cycle attractor in the tail Gated Delta Net
recurrent layers (blk.56, blk.58, blk.61, blk.62):
  1. Restores fast-decay reset heads in ssm_a (matching healthy blk.57 / blk.60)
     and clamps any ultra-slow tail heads (> -0.05) to <= -0.10 so recurrent
     state cannot accumulate indefinitely over long contexts/generations.
  2. Scales down inflated ssm_norm.weight in blk.61 (13.56 -> 11.68) and
     blk.62 (13.90 -> 11.68) to match healthy blk.60.
  3. Scales down outlier post_attention_norm.weight in blk.61 (98.17 -> 95.57)
     to the mean of adjacent blk.60 and blk.62.

The original model file is never modified in-place.
"""

import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, r"C:\Users\mshat\Desktop\cascade\llama.cpp\gguf-py")
import gguf  # noqa: E402

RESET_HEADS: dict[int, float] = {
    6: -3.032500,
    38: -3.409500,
    17: -2.043900,
    23: -1.500000,
    9: -1.000000,
    35: -1.000000,
}

# Any tail ssm_a head slower than -0.05 has >95% per-token retention before dt;
# clamping to -0.10 prevents runaway recurrent accumulation over long sessions.
TAIL_MAX_SSM_A = -0.10


def compute_patched_ssm_a(arr: np.ndarray) -> np.ndarray:
    """Apply reset_heads and clamp ultra-slow heads in a tail ssm_a vector."""
    out = arr.astype(np.float32).copy()
    for h_idx, val in RESET_HEADS.items():
        if 0 <= h_idx < len(out):
            out[h_idx] = val
    slow_mask = out > TAIL_MAX_SSM_A
    out[slow_mask] = TAIL_MAX_SSM_A
    return out


def scale_norm_to_target(arr: np.ndarray, target_norm: float) -> np.ndarray:
    """Rescale a 1D norm weight vector to `target_norm` preserving direction."""
    out = arr.astype(np.float32).copy()
    cur = float(np.linalg.norm(out))
    if cur <= 0.0:
        raise ValueError(f"cannot rescale zero-norm tensor (cur={cur})")
    out *= target_norm / cur
    return out


def patch_bonsai25_model(src_path: Path, dst_path: Path) -> int:
    print("=== Surgical Weight-Space Intervention: Bonsai-2.5 PQ2_0-mtp ===")
    print(f"Source Model: {src_path}")
    print(f"Target Model: {dst_path}")
    print(f"Source Size:  {src_path.stat().st_size / 1e9:.3f} GB")

    t0 = time.time()
    print("\n[Phase 3] Creating isolated sandbox copy...")
    if dst_path.exists():
        print(f"  Removing existing destination: {dst_path}")
        dst_path.unlink()
    shutil.copyfile(src_path, dst_path)
    print(f"  Sandbox copy created in {time.time() - t0:.2f}s.")

    print("\n[Phase 4] Inspecting tensor metadata...")
    reader = gguf.GGUFReader(str(dst_path))
    t_map = {t.name: t for t in reader.tensors}

    l60_ssm_norm_target = float(np.linalg.norm(t_map["blk.60.ssm_norm.weight"].data.astype(np.float32)))
    l60_pan = float(np.linalg.norm(t_map["blk.60.post_attention_norm.weight"].data.astype(np.float32)))
    l62_pan = float(np.linalg.norm(t_map["blk.62.post_attention_norm.weight"].data.astype(np.float32)))
    l61_pan_target = (l60_pan + l62_pan) / 2.0

    print(f"  Reference Layer 60 ssm_norm norm   : {l60_ssm_norm_target:.4f}")
    print(f"  Target Layer 61 post_attn_norm norm: {l61_pan_target:.4f}")

    patches: dict[str, tuple[int, np.ndarray]] = {}
    for layer in (56, 58, 61, 62):
        key = f"blk.{layer}.ssm_a"
        if key in t_map:
            t = t_map[key]
            patches[key] = (t.data_offset, compute_patched_ssm_a(t.data))

    for layer in (61, 62):
        key = f"blk.{layer}.ssm_norm.weight"
        t = t_map[key]
        patches[key] = (t.data_offset, scale_norm_to_target(t.data, l60_ssm_norm_target))

    pan_key = "blk.61.post_attention_norm.weight"
    t_pan = t_map[pan_key]
    patches[pan_key] = (t_pan.data_offset, scale_norm_to_target(t_pan.data, l61_pan_target))

    print(f"\n[Phase 4] Applying binary weight patches to {len(patches)} tensors...")
    with open(dst_path, "r+b") as f:
        for name, (offset, arr) in patches.items():
            f.seek(offset)
            raw_bytes = arr.astype(np.float32).tobytes()
            assert len(raw_bytes) == arr.nbytes, f"Byte size mismatch for {name}"
            assert np.all(np.isfinite(arr)), f"Non-finite values in {name}"
            f.write(raw_bytes)
            print(f"  Patched {name:34s}: offset={offset} ({len(raw_bytes)} bytes)")

    print("\n[Phase 5] Verifying patched model integrity...")
    v_reader = gguf.GGUFReader(str(dst_path))
    v_map = {t.name: t for t in v_reader.tensors}
    for name in patches:
        d = v_map[name].data.astype(np.float32)
        n = float(np.linalg.norm(d))
        assert np.all(np.isfinite(d)), f"Verification failed: non-finite {name}"
        print(f"  Verified {name:34s}: norm={n:8.4f} min={np.min(d):8.4f} max={np.max(d):8.4f}")

    print("\nAll surgical interventions completed successfully for Bonsai-2.5 PQ2_0-mtp.")
    return 0


if __name__ == "__main__":
    src = Path(r"D:\LLM Models\Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf")
    dst = Path(r"D:\LLM Models\Ternary-Bonsai-2.5-27B-PQ2_0-mtp_patched.gguf")
    sys.exit(patch_bonsai25_model(src, dst))

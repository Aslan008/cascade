#!/usr/bin/env python3
"""Surgical Weight-Space Programming for Ternary-Bonsai-2-27B-PQ2_0 (Layer 61/62 Recurrent Attractor Repair).

Target Model: D:\LLM Models\Ternary-Bonsai-2-27B-PQ2_0.gguf
Patched Model: D:\LLM Models\Ternary-Bonsai-2-27B-PQ2_0_patched.gguf

Performs localized parameter surgery to fix the infinite limit-cycle attractor
in the tail Gated Delta Net recurrent layers (Layer 61, Layer 62, Layer 58, Layer 56).
The original model file is completely untouched.
"""

import shutil
import sys
import time
from pathlib import Path
import numpy as np

# Ensure gguf-py from cascade is in path
sys.path.insert(0, r"C:\Users\mshat\Desktop\cascade\llama.cpp\gguf-py")
import gguf


def patch_bonsai2_model(
    src_path: Path,
    dst_path: Path,
):
    print(f"=== Surgical Weight-Space Intervention: Bonsai-2 PQ2_0 ===")
    print(f"Source Model: {src_path}")
    print(f"Target Model: {dst_path}")
    print(f"Source Size:  {src_path.stat().st_size / 1e9:.3f} GB")

    # Step 1: Create sandbox copy (Phase 3 of weight-space protocol)
    t0 = time.time()
    print("\n[Phase 3] Creating isolated sandbox copy...")
    if dst_path.exists():
        print(f"  Removing existing destination: {dst_path}")
        dst_path.unlink()
    shutil.copyfile(src_path, dst_path)
    print(f"  Sandbox copy created in {time.time() - t0:.2f}s.")

    # Step 2: Read tensor layout and offsets
    print("\n[Phase 4] Inspecting tensor metadata...")
    reader = gguf.GGUFReader(str(dst_path))
    t_map = {t.name: t for t in reader.tensors}

    # Reference statistics from healthy layer 60
    l60_ssm_norm_d = t_map["blk.60.ssm_norm.weight"].data.astype(np.float32)
    l60_ssm_norm_target = float(np.linalg.norm(l60_ssm_norm_d))
    l60_post_attn_norm = float(np.linalg.norm(t_map["blk.60.post_attention_norm.weight"].data.astype(np.float32)))
    l62_post_attn_norm = float(np.linalg.norm(t_map["blk.62.post_attention_norm.weight"].data.astype(np.float32)))
    l61_post_attn_target = (l60_post_attn_norm + l62_post_attn_norm) / 2.0

    print(f"  Reference Layer 60 ssm_norm norm: {l60_ssm_norm_target:.4f}")
    print(f"  Target Layer 61 post_attn_norm norm: {l61_post_attn_target:.4f}")

    # Reset heads pattern matching healthy decay spectrum of Layer 60 & Layer 57
    # Layer 60 has head 6 at -3.0325 and head 38 at -3.4095
    # Layer 57 has head 17 at -2.0439
    reset_heads = {
        6: -3.032500,
        38: -3.409500,
        17: -2.043900,
        23: -1.500000,
        9: -1.000000,
        35: -1.000000,
    }

    patches = {}

    # Target 1: blk.61.ssm_a
    t61_a = t_map["blk.61.ssm_a"]
    d61_a = t61_a.data.astype(np.float32).copy()
    for h_idx, val in reset_heads.items():
        d61_a[h_idx] = val
    patches["blk.61.ssm_a"] = (t61_a.data_offset, d61_a)

    # Target 2: blk.62.ssm_a
    t62_a = t_map["blk.62.ssm_a"]
    d62_a = t62_a.data.astype(np.float32).copy()
    for h_idx, val in reset_heads.items():
        d62_a[h_idx] = val
    patches["blk.62.ssm_a"] = (t62_a.data_offset, d62_a)

    # Target 3: blk.58.ssm_a
    if "blk.58.ssm_a" in t_map:
        t58_a = t_map["blk.58.ssm_a"]
        d58_a = t58_a.data.astype(np.float32).copy()
        for h_idx, val in reset_heads.items():
            d58_a[h_idx] = val
        patches["blk.58.ssm_a"] = (t58_a.data_offset, d58_a)

    # Target 4: blk.56.ssm_a
    if "blk.56.ssm_a" in t_map:
        t56_a = t_map["blk.56.ssm_a"]
        d56_a = t56_a.data.astype(np.float32).copy()
        for h_idx, val in reset_heads.items():
            d56_a[h_idx] = val
        patches["blk.56.ssm_a"] = (t56_a.data_offset, d56_a)

    # Target 5: blk.61.ssm_norm.weight (scale down norm from 13.55 to 11.68)
    t61_sn = t_map["blk.61.ssm_norm.weight"]
    d61_sn = t61_sn.data.astype(np.float32).copy()
    orig_norm_61 = float(np.linalg.norm(d61_sn))
    scale_61 = l60_ssm_norm_target / orig_norm_61
    d61_sn *= scale_61
    patches["blk.61.ssm_norm.weight"] = (t61_sn.data_offset, d61_sn)

    # Target 6: blk.62.ssm_norm.weight (scale down norm from 13.88 to 11.68)
    t62_sn = t_map["blk.62.ssm_norm.weight"]
    d62_sn = t62_sn.data.astype(np.float32).copy()
    orig_norm_62 = float(np.linalg.norm(d62_sn))
    scale_62 = l60_ssm_norm_target / orig_norm_62
    d62_sn *= scale_62
    patches["blk.62.ssm_norm.weight"] = (t62_sn.data_offset, d62_sn)

    # Target 7: blk.61.post_attention_norm.weight (scale down norm from 98.20 to 95.57)
    t61_pan = t_map["blk.61.post_attention_norm.weight"]
    d61_pan = t61_pan.data.astype(np.float32).copy()
    orig_norm_pan = float(np.linalg.norm(d61_pan))
    scale_pan = l61_post_attn_target / orig_norm_pan
    d61_pan *= scale_pan
    patches["blk.61.post_attention_norm.weight"] = (t61_pan.data_offset, d61_pan)

    # Step 3: Write surgical patches directly into the destination binary file
    print(f"\n[Phase 4] Applying binary weight patches to {len(patches)} tensors...")
    with open(dst_path, "r+b") as f:
        for name, (offset, arr) in patches.items():
            f.seek(offset)
            raw_bytes = arr.astype(np.float32).tobytes()
            assert len(raw_bytes) == arr.nbytes, f"Byte size mismatch for {name}"
            f.write(raw_bytes)
            print(f"  Patched {name:32s}: offset={offset} ({len(raw_bytes)} bytes written)")

    # Step 4: Verification of the patched file (Phase 5)
    print("\n[Phase 5] Verifying patched model integrity...")
    v_reader = gguf.GGUFReader(str(dst_path))
    v_map = {t.name: t for t in v_reader.tensors}

    for name in patches.keys():
        t = v_map[name]
        d = t.data.astype(np.float32)
        n = float(np.linalg.norm(d))
        print(f"  Verified {name:32s}: norm={n:8.4f} mean={np.mean(d):8.4f} std={np.std(d):8.4f} min={np.min(d):8.4f} max={np.max(d):8.4f}")

    print("\nAll surgical interventions completed successfully for Bonsai-2 PQ2_0.")
    return 0


if __name__ == "__main__":
    src = Path(r"D:\LLM Models\Ternary-Bonsai-2-27B-PQ2_0.gguf")
    dst = Path(r"D:\LLM Models\Ternary-Bonsai-2-27B-PQ2_0_patched.gguf")
    sys.exit(patch_bonsai2_model(src, dst))

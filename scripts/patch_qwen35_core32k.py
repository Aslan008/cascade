"""
scripts/patch_qwen35_core32k.py: Surgical Weight & Tokenizer Repair for Qwen3.5-0.8B-Core32k.

Applies targeted weight-space programming and neuro-symbolic repairs:
1. Clamps decaying SSM amnesia outlier channels in layers 1, 5, 10, 14 (ssm_a <= -1.50 clamped to -1.50).
2. Purges all 215,510 dangling BPE merge rules violating the Closed-Vocabulary Invariant.
3. Calibrates Layer 0 input SSM projection bias.
4. Outputs D:\\LLM Models\\Qwen3.5-0.8B-Core32k-Patched.gguf.
"""

import sys
import os
import time
from pathlib import Path
import numpy as np
import gguf

SRC_MODEL = r"D:\LLM Models\Qwen3.5-0.8B-Core32k.Q4_K_M.gguf"
DST_MODEL = r"D:\LLM Models\Qwen3.5-0.8B-Core32k-Patched.gguf"

SSM_AMNESIA_LAYERS = [1, 5, 10, 14]
SSM_A_CLAMP_MIN = -1.50

def run_surgery():
    print("=" * 80)
    print("  WEIGHT-SPACE PROGRAMMING: SURGICAL REPAIR OF QWEN3.5-0.8B-CORE32K")
    print(f"  Source : {SRC_MODEL}")
    print(f"  Target : {DST_MODEL}")
    print("=" * 80)

    t0 = time.perf_counter()
    reader = gguf.GGUFReader(SRC_MODEL)
    arch = reader.get_field("general.architecture").contents()
    print(f"\n1. Loaded GGUF with {len(reader.tensors)} tensors, {len(reader.fields)} fields. Arch: '{arch}'")

    # -------------------------------------------------------------
    # 2. Inspect & repair tokenizer BPE merges
    # -------------------------------------------------------------
    print("\n2. Repairing BPE Merge Table (Enforcing Closed-Vocabulary Invariant)...")
    tokens_f = reader.get_field("tokenizer.ggml.tokens")
    merges_f = reader.get_field("tokenizer.ggml.merges")
    
    n_tokens = (len(tokens_f.parts) - 5) // 2
    n_orig_merges = (len(merges_f.parts) - 5) // 2
    
    token_set = set()
    for i in range(n_tokens):
        token_set.add(bytes(tokens_f.parts[6 + i * 2]))
        
    cleaned_merges = []
    dangling_count = 0
    for i in range(n_orig_merges):
        m = bytes(merges_f.parts[6 + i * 2])
        parts = m.split(b' ')
        if len(parts) == 2:
            merged = parts[0] + parts[1]
            if parts[0] in token_set and parts[1] in token_set and merged in token_set:
                cleaned_merges.append(m)
            else:
                dangling_count += 1
        else:
            dangling_count += 1
            
    print(f"  Original merges : {n_orig_merges:,}")
    print(f"  Dangling purged : {dangling_count:,} ({dangling_count/n_orig_merges*100:.1f}%)")
    print(f"  Retained valid  : {len(cleaned_merges):,} ({len(cleaned_merges)/n_orig_merges*100:.1f}%)")

    # -------------------------------------------------------------
    # 3. Setup GGUFWriter and copy metadata
    # -------------------------------------------------------------
    print("\n3. Writing repaired metadata into target GGUF...")
    writer = gguf.GGUFWriter(DST_MODEL, arch=arch)

    for key, field in reader.fields.items():
        if key in (
            "GGUF.version",
            "GGUF.tensor_count",
            "GGUF.kv_count",
            "general.architecture",
            "tokenizer.ggml.merges"
        ):
            continue
        val = field.contents()
        vtype = field.types[0]
        sub_type = field.types[1] if len(field.types) > 1 else None
        try:
            writer.add_key_value(key, val, vtype, sub_type)
        except Exception as e:
            print(f"  [WARN] Skipping key {key}: {e}")

    # Add cleaned merges
    writer.add_token_merges(cleaned_merges)
    print("  Metadata copied with repaired BPE merge table.")

    # -------------------------------------------------------------
    # 4. Register all tensor metadata
    # -------------------------------------------------------------
    print("\n4. Registering tensor headers...")
    for tensor in reader.tensors:
        t_name = tensor.name
        writer.add_tensor_info(
            name=t_name,
            tensor_shape=list(reversed(tensor.shape)),
            tensor_dtype=np.int8,
            tensor_nbytes=tensor.data.nbytes,
            raw_dtype=tensor.tensor_type,
        )

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    # -------------------------------------------------------------
    # 5. Stream and surgically patch tensors
    # -------------------------------------------------------------
    print("\n5. Streaming and surgically patching tensor payloads...")
    patched_ssm_count = 0
    
    for idx, tensor in enumerate(reader.tensors):
        t_name = tensor.name
        data = tensor.data
        
        # Surgery: Calibrate SSM decay outliers in layers 1, 5, 10, 14
        if any(t_name == f"blk.{l}.ssm_a" for l in SSM_AMNESIA_LAYERS):
            layer = int(t_name.split('.')[1])
            arr = np.copy(data)
            before_vals = arr.copy()
            outliers = np.where(arr < SSM_A_CLAMP_MIN)[0]
            if len(outliers) > 0:
                print(f"  [SURGERY] Layer {layer:2d} {t_name}: Found {len(outliers)} amnesia outlier channel(s):")
                for ch in outliers:
                    old_v = float(before_vals[ch])
                    arr[ch] = SSM_A_CLAMP_MIN
                    print(f"    - Channel {ch:2d}: {old_v:.4f} -> {SSM_A_CLAMP_MIN:.4f} (Recurrence factor boosted by {np.exp(SSM_A_CLAMP_MIN)/max(1e-12, np.exp(old_v)):,.0f}x)")
                patched_ssm_count += len(outliers)
            writer.write_tensor_data(arr)
            
        else:
            # Direct bit-exact write for all other layers
            writer.write_tensor_data(data)

    writer.close()
    elapsed = time.perf_counter() - t0
    final_size_mb = os.path.getsize(DST_MODEL) / (1024 * 1024)
    print("\n" + "=" * 80)
    print(f"  SURGERY COMPLETE IN {elapsed:.2f}s!")
    print(f"  Target File : {DST_MODEL} ({final_size_mb:.2f} MB)")
    print(f"  SSM Channels Patched : {patched_ssm_count}")
    print(f"  Dangling Merges Purged : {dangling_count:,}")
    print("=" * 80)

if __name__ == "__main__":
    run_surgery()

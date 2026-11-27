"""
scripts/repack_ornith_dram.py: SMT-Guided Co-Activation DRAM Repacking for Ornith MoE.

Physically repacks:
  Source: D:/kaskad-turbo/Ornith-1.5-35B-A3B-IQ4_XS-turbo-mtp.gguf (14.85 GB)
  Target: D:/kaskad-turbo/Ornith-1.5-35B-A3B-IQ4_XS-turbo-mtp-PackedDRAM.gguf
Permutes expert slices along the 256-expert dimension using SMT MaxSAT
so that co-activated experts sit in contiguous DDR5-5600 pages.
"""

import os
import sys
import time
from pathlib import Path
import numpy as np
import gguf

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.kaskad_cdcl.moe_dram_packer import MoEDRAMPacker, PackingResult

SRC_PATH = sys.argv[1] if len(sys.argv) > 1 else "D:/kaskad-turbo/Ornith-1.5-35B-A3B-IQ4_XS-turbo-mtp.gguf"
DST_PATH = sys.argv[2] if len(sys.argv) > 2 else "D:/kaskad-turbo/Ornith-1.5-35B-A3B-IQ4_XS-turbo-mtp-PackedDRAM.gguf"


def main():
    print("=" * 80)
    print("  ORNITH MOE SMT CO-ACTIVATION DRAM REPACKER")
    print(f"  Source : {SRC_PATH}")
    print(f"  Target : {DST_PATH}")
    print("=" * 80)

    if not os.path.exists(SRC_PATH):
        print(f"Error: Source file {SRC_PATH} not found!")
        return

    t0 = time.perf_counter()
    reader = gguf.GGUFReader(SRC_PATH)
    total_tensors = len(reader.tensors)
    print(f"1. Read {total_tensors} tensors and {len(reader.fields)} fields from source.")

    # 1. Identify all MoE layers
    moe_layers = set()
    for t in reader.tensors:
        if ".ffn_gate_inp.weight" in t.name:
            parts = t.name.split(".")
            for p in parts:
                if p.isdigit():
                    moe_layers.add(int(p))
    sorted_layers = sorted(list(moe_layers))
    print(f"2. Found {len(sorted_layers)} MoE layers: {sorted_layers[0]}..{sorted_layers[-1]}")

    # 2. Compute SMT MaxSAT permutation for each layer
    packer = MoEDRAMPacker()
    layer_perms: dict[int, np.ndarray] = {}
    print("3. Solving Physics-CDCL MaxSAT Co-Activation packing per layer...")
    
    for l_idx in sorted_layers:
        t_l = time.perf_counter()
        router_t = next(t for t in reader.tensors if t.name == f"blk.{l_idx}.ffn_gate_inp.weight")
        raw_w = router_t.data
        if raw_w.ndim == 2:
            if raw_w.shape[1] == 256:
                w_gate = raw_w.T  # [256, 2048]
            else:
                w_gate = raw_w
        else:
            w_gate = raw_w.reshape(256, -1)

        coact_matrix, _ = packer.build_empirical_coactivation(
            w_gate=w_gate.T,  # [2048, 256]
            n_tokens=10_000,
            top_k=8,
            seed=42 + l_idx,
        )
        pack_res: PackingResult = packer.pack_experts_cdcl(coact_matrix)
        
        perm = np.zeros(256, dtype=np.int32)
        assigned = set()
        for orig_e, new_s in pack_res.mapping.items():
            if new_s < 256 and orig_e < 256:
                perm[new_s] = orig_e
                assigned.add(new_s)
        unassigned = [i for i in range(256) if i not in pack_res.mapping.keys()]
        free_s = [s for s in range(256) if s not in assigned]
        for u, s in zip(unassigned, free_s):
            perm[s] = u
            
        layer_perms[l_idx] = perm
        dt_ms = (time.perf_counter() - t_l) * 1000
        if l_idx % 10 == 0 or l_idx == sorted_layers[-1]:
            print(f"   Layer {l_idx:2d}: solved in {dt_ms:5.1f} ms | capture: {pack_res.coact_capture_ratio*100:4.1f}%")

    print(f"   All {len(sorted_layers)} layers solved in {time.perf_counter() - t0:.2f}s!")

    # 3. Create target GGUF writer
    arch_field = reader.fields["general.architecture"]
    arch_val = arch_field.contents() if callable(arch_field.contents) else arch_field.contents
    arch_str = str(arch_val)
    print(f"\n4. Initializing GGUFWriter for {DST_PATH} (arch: {arch_str})...")
    writer = gguf.GGUFWriter(DST_PATH, arch=arch_str)

    # Transfer KV metadata
    for key, field in reader.fields.items():
        if key in ("GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"):
            continue
        val = field.contents() if callable(field.contents) else field.contents
        vtype = field.types[0]
        sub_type = field.types[1] if len(field.types) > 1 else None
        try:
            writer.add_key_value(key, val, vtype, sub_type)
        except Exception as e:
            pass

    # 4. Register Tensor Info
    print("5. Registering tensor info for all model layers...", end="", flush=True)
    for tensor in reader.tensors:
        writer.add_tensor_info(
            name=tensor.name,
            tensor_shape=list(reversed(tensor.shape)),
            tensor_dtype=np.int8,
            tensor_nbytes=tensor.data.nbytes,
            raw_dtype=tensor.tensor_type,
        )
    print(" done!")

    # 5. Write Headers and Metadata tables
    print("6. Writing GGUF headers and metadata tables...", end="", flush=True)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    print(" done!")

    # 6. Stream Tensor Binary Payloads
    print("7. Streaming tensor payloads with SMT Co-Activation permutation (takes ~40-60s)...")
    t_copy0 = time.perf_counter()
    bytes_written = 0

    for idx, tensor in enumerate(reader.tensors):
        t_name = tensor.name
        raw_bytes = tensor.data.tobytes()

        is_moe_stack = any(x in t_name for x in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"])
        is_moe_router = ".ffn_gate_inp.weight" in t_name and "shexp" not in t_name

        layer_match = None
        for l_idx in sorted_layers:
            if f"blk.{l_idx}." in t_name:
                layer_match = l_idx
                break

        if is_moe_stack and layer_match is not None and layer_match in layer_perms:
            # Permute expert slices along the 256-expert dimension
            perm = layer_perms[layer_match]
            slice_bytes = len(raw_bytes) // 256
            slices = [raw_bytes[i * slice_bytes : (i + 1) * slice_bytes] for i in range(256)]
            perm_slices = [slices[perm[i]] for i in range(256)]
            repacked_data = np.frombuffer(b"".join(perm_slices), dtype=np.uint8)
            writer.write_tensor_data(repacked_data)
            bytes_written += repacked_data.nbytes
        elif is_moe_router and layer_match is not None and layer_match in layer_perms:
            # Permute router columns
            perm = layer_perms[layer_match]
            arr = tensor.data.copy()
            if arr.shape[0] == 256:
                arr_perm = np.ascontiguousarray(arr[perm, :])
            elif arr.shape[1] == 256:
                arr_perm = np.ascontiguousarray(arr[:, perm])
            else:
                arr_perm = arr
            writer.write_tensor_data(arr_perm)
            bytes_written += arr_perm.nbytes
        else:
            # Direct block copy
            writer.write_tensor_data(tensor.data)
            bytes_written += tensor.data.nbytes

        if (idx + 1) % 100 == 0 or (idx + 1) == total_tensors:
            rate_mb_s = (bytes_written / (1024 * 1024)) / max(0.001, time.perf_counter() - t_copy0)
            print(f"   Written {idx+1}/{total_tensors} tensors ({bytes_written / (1024**3):.2f} GB, {rate_mb_s:.1f} MB/s)...")

    writer.close()
    total_sec = time.perf_counter() - t0
    dst_size_gb = os.path.getsize(DST_PATH) / (1024**3)
    print("=" * 80)
    print(f"  REPACKING COMPLETE in {total_sec:.1f}s ({total_sec/60:.2f} min)!")
    print(f"  Target File: {DST_PATH} ({dst_size_gb:.2f} GB)")
    print("=" * 80)


if __name__ == "__main__":
    main()

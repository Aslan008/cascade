#!/usr/bin/env python3
"""Build DFlash drafter with group-64 token_embd.weight and full tokenizer."""
import struct
import sys
import time
from pathlib import Path
import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))
import kaskad_plan.ggufmeta
from gguf import GGUFReader

SRC = Path(r"D:\LLM Models\Ternary-Bonsai-27B-dspark-Q4_1.gguf")
MAIN = Path(r"D:\LLM Models\Ternary-Bonsai-27B-Q2_g64.gguf")
DST = Path(r"D:\LLM Models\Ternary-Bonsai-27B-dflash-Q4_1.gguf")

DROPPED_TENSORS = {
    "output.weight",
    "dspark.confidence_head.bias",
    "dspark.confidence_head.weight",
    "dspark.log_snr_fc1.bias",
    "dspark.log_snr_fc1.weight",
    "dspark.log_snr_fc2.bias",
    "dspark.log_snr_fc2.weight",
    "dspark.markov_head_a.weight",
    "dspark.markov_head_b.weight",
}

TENSOR_RENAME = {
    "dspark.fc.weight": "fc.weight",
    "dspark.hidden_norm.weight": "enc.output_norm.weight",
}


def build_dflash():
    t_start = time.time()
    print(f"Reading drafter: {SRC}")
    reader = GGUFReader(str(SRC))

    kept_tensors = []
    for t in reader.tensors:
        if t.name in DROPPED_TENSORS:
            continue
        new_name = TENSOR_RENAME.get(t.name, t.name)
        n_bytes = t.n_bytes
        kept_tensors.append((t, new_name, n_bytes))

    print(f"Kept tensors: {len(kept_tensors)}")

    # Compute new data offsets
    cur_offset = 0
    tensor_offsets = []
    for t, new_name, n_bytes in kept_tensors:
        tensor_offsets.append(cur_offset)
        pad = (32 - (n_bytes % 32)) % 32
        cur_offset += n_bytes + pad

    total_tensor_bytes = cur_offset
    print(f"Total tensor data: {total_tensor_bytes / 1e6:.1f} MB")

    kv_list = []

    def add_str(k, v):
        encoded = v.encode("utf-8")
        kv_list.append((k, 8, struct.pack("<Q", len(encoded)) + encoded))

    def add_u32(k, v):
        kv_list.append((k, 4, struct.pack("<I", v)))

    def add_i32(k, v):
        kv_list.append((k, 5, struct.pack("<i", v)))

    def add_f32(k, v):
        kv_list.append((k, 6, struct.pack("<f", v)))

    def add_bool(k, v):
        kv_list.append((k, 7, struct.pack("<?", v)))

    def add_i32_arr(k, arr):
        payload = struct.pack("<IQ", 5, len(arr)) + b"".join(struct.pack("<i", x) for x in arr)
        kv_list.append((k, 9, payload))

    add_str("general.architecture", "dflash")
    add_u32("general.quantization_version", 2)
    add_str("general.type", "model")
    add_str("general.name", "Bonsai-27B-dflash")
    add_str("general.size_label", "5.6B")

    add_u32("dflash.block_count", 6)
    add_u32("dflash.context_length", 32768)
    add_u32("dflash.embedding_length", 5120)
    add_u32("dflash.feed_forward_length", 5120)
    add_u32("dflash.attention.head_count", 40)
    add_u32("dflash.attention.head_count_kv", 4)
    add_f32("dflash.rope.freq_base", 10000000.0)
    add_f32("dflash.attention.layer_norm_rms_epsilon", 1e-06)
    add_u32("dflash.attention.key_length", 128)
    add_u32("dflash.attention.value_length", 128)
    add_u32("dflash.block_size", 4)
    add_u32("dflash.mask_token_id", 248319)
    add_u32("tokenizer.ggml.mask_token_id", 248319)
    add_i32_arr("dflash.target_layers", [1, 16, 31, 46, 61])
    add_u32("dflash.vocab_size", 248320)

    # Copy tokenizer fields from main model
    print(f"Reading tokenizer from main model: {MAIN}")
    tok_count = 0
    with open(MAIN, "rb") as f_main:
        f_main.seek(16)
        nkv_main = struct.unpack("<Q", f_main.read(8))[0]
        for _ in range(nkv_main):
            klen = struct.unpack("<Q", f_main.read(8))[0]
            k = f_main.read(klen).decode("utf-8")
            vtype = struct.unpack("<I", f_main.read(4))[0]
            val_start = f_main.tell()

            def _skip(t):
                if t in (0, 1, 7): f_main.seek(1, 1)
                elif t in (2, 3): f_main.seek(2, 1)
                elif t in (4, 5, 6): f_main.seek(4, 1)
                elif t in (10, 11, 12): f_main.seek(8, 1)
                elif t == 8:
                    slen = struct.unpack("<Q", f_main.read(8))[0]
                    f_main.seek(slen, 1)
                elif t == 9:
                    st, sn = struct.unpack("<IQ", f_main.read(12))
                    for _ in range(sn): _skip(st)

            _skip(vtype)
            val_end = f_main.tell()
            if k.startswith("tokenizer."):
                f_main.seek(val_start)
                vdata = f_main.read(val_end - val_start)
                kv_list.append((k, vtype, vdata))
                tok_count += 1
                f_main.seek(val_end)

    print(f"Copied {tok_count} tokenizer fields")
    print(f"Total KV metadata entries: {len(kv_list)}")

    tmp_dst = DST.with_suffix(".tmp")
    with open(SRC, "rb") as f_in, open(tmp_dst, "wb") as f_out:
        f_out.write(b"GGUF")
        f_out.write(struct.pack("<I", 3))
        f_out.write(struct.pack("<QQ", len(kept_tensors), len(kv_list)))

        for k, vtype, vdata in kv_list:
            k_bytes = k.encode("utf-8")
            f_out.write(struct.pack("<Q", len(k_bytes)) + k_bytes)
            f_out.write(struct.pack("<I", vtype))
            f_out.write(vdata)

        for (t, new_name, n_bytes), new_off in zip(kept_tensors, tensor_offsets):
            raw_name = new_name.encode("utf-8")
            f_out.write(struct.pack("<Q", len(raw_name)) + raw_name)
            f_out.write(struct.pack("<I", len(t.shape)))
            for dim in t.shape:
                f_out.write(struct.pack("<Q", dim))
            f_out.write(struct.pack("<I", int(t.tensor_type)))
            f_out.write(struct.pack("<Q", new_off))

        hdr_len = f_out.tell()
        pad_hdr = (32 - (hdr_len % 32)) % 32
        if pad_hdr:
            f_out.write(b"\x00" * pad_hdr)

        print(f"Header size: {f_out.tell() / 1e6:.2f} MB")

        # Copy tensor data
        for i, (t, new_name, n_bytes) in enumerate(kept_tensors):
            f_in.seek(t.data_offset)
            rem = t.n_bytes
            chunk_size = 64 * 1024 * 1024
            while rem > 0:
                n = min(rem, chunk_size)
                buf = f_in.read(n)
                f_out.write(buf)
                rem -= n

            pad = (32 - (n_bytes % 32)) % 32
            if pad:
                f_out.write(b"\x00" * pad)

            if (i + 1) % 25 == 0 or (i + 1) == len(kept_tensors):
                print(f"  Processed {i + 1}/{len(kept_tensors)} tensors...")

    tmp_dst.replace(DST)
    t_elapsed = time.time() - t_start
    final_sz = DST.stat().st_size
    print(f"Successfully created {DST} in {t_elapsed:.1f}s ({final_sz / 1e6:.1f} MB / {final_sz / 1e9:.2f} GB)")
    return 0


if __name__ == "__main__":
    sys.exit(build_dflash())

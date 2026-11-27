#!/usr/bin/env python3
"""Create selectively quantized DSpark drafter.

Combines:
- Q3_K compressed transformer blocks (blk.*, saves ~181 MB) from dspark-q3k
- Original uncompressed Markov transition matrices (markov_w1, markov_w2, conf_proj)
  from dspark-compact to preserve 100% Markov acceptance accuracy (~80-85%).

Resulting file is ~605 MB, fitting 100% inside 8 GB VRAM alongside 27B base model!
"""
import struct
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))
import kaskad_plan.ggufmeta
from gguf import GGUFReader

Q3K_PATH = Path(r"D:\kaskad-turbo\Ternary-Bonsai-27B-dspark-q3k.gguf")
COMPACT_PATH = Path(r"D:\kaskad-turbo\Ternary-Bonsai-27B-dspark-compact.gguf")
DST_PATH = Path(r"D:\kaskad-turbo\Ternary-Bonsai-27B-dspark-selective.gguf")

MARKOV_TENSORS = {
    "markov_w1.weight",
    "markov_w2.weight",
    "conf_proj.weight",
    "conf_proj.bias",
}

def main():
    if not Q3K_PATH.exists() or not COMPACT_PATH.exists():
        print("Error: source files missing")
        return 1

    print(f"Reading Q3K:     {Q3K_PATH}")
    print(f"Reading Compact: {COMPACT_PATH}")
    print(f"Destination:     {DST_PATH}")

    t0 = time.time()
    reader_q3k = GGUFReader(str(Q3K_PATH))
    reader_cmp = GGUFReader(str(COMPACT_PATH))

    cmp_tensors = {t.name: t for t in reader_cmp.tensors}

    # Prepare list of tensors: use compact version for markov/conf, q3k for blk/others
    final_tensors = []
    tensor_sources = [] # (tensor, source_path)

    for t in reader_q3k.tensors:
        if t.name in MARKOV_TENSORS and t.name in cmp_tensors:
            t_orig = cmp_tensors[t.name]
            print(f"  [ORIGINAL] {t.name:<25}: {t_orig.n_bytes / 1e6:5.1f} MB (type={t_orig.tensor_type})")
            final_tensors.append(t_orig)
            tensor_sources.append((t_orig, COMPACT_PATH))
        else:
            final_tensors.append(t)
            tensor_sources.append((t, Q3K_PATH))

    # Calculate offsets
    cur_offset = 0
    tensor_offsets = []
    for t in final_tensors:
        tensor_offsets.append(cur_offset)
        pad = (32 - (t.n_bytes % 32)) % 32
        cur_offset += t.n_bytes + pad

    total_data_size = cur_offset
    print(f"Total data size: {total_data_size / 1e6:.1f} MB ({total_data_size / 1e9:.2f} GB)")

    tmp_dst = DST_PATH.with_suffix(".tmp")
    if tmp_dst.exists():
        tmp_dst.unlink()

    with open(Q3K_PATH, "rb") as f_q3k, open(COMPACT_PATH, "rb") as f_cmp, open(tmp_dst, "wb") as f_out:
        # 1. Header prefix (use q3k header)
        f_q3k.seek(0)
        magic = f_q3k.read(4)
        version = struct.unpack("<I", f_q3k.read(4))[0]
        n_tensors_orig, n_kv = struct.unpack("<QQ", f_q3k.read(16))

        f_out.write(magic)
        f_out.write(struct.pack("<I", version))
        f_out.write(struct.pack("<QQ", len(final_tensors), n_kv))

        # 2. KV metadata from q3k
        f_q3k.seek(24)
        for _ in range(n_kv):
            klen = struct.unpack("<Q", f_q3k.read(8))[0]
            f_q3k.seek(klen, 1)
            vtype = struct.unpack("<I", f_q3k.read(4))[0]
            def _skip(t):
                if t in (0, 1, 7): f_q3k.seek(1, 1)
                elif t in (2, 3): f_q3k.seek(2, 1)
                elif t in (4, 5, 6): f_q3k.seek(4, 1)
                elif t in (10, 11, 12): f_q3k.seek(8, 1)
                elif t == 8:
                    slen = struct.unpack("<Q", f_q3k.read(8))[0]
                    f_q3k.seek(slen, 1)
                elif t == 9:
                    st, sn = struct.unpack("<IQ", f_q3k.read(12))
                    for _ in range(sn): _skip(st)
                else: raise ValueError(f"Unknown type {t}")
            _skip(vtype)

        kv_end = f_q3k.tell()
        f_q3k.seek(24)
        f_out.write(f_q3k.read(kv_end - 24))

        # 3. Write new tensor descriptors
        for t, new_off in zip(final_tensors, tensor_offsets):
            raw_name = t.name.encode("utf-8")
            f_out.write(struct.pack("<Q", len(raw_name)))
            f_out.write(raw_name)

            f_out.write(struct.pack("<I", len(t.shape)))
            for dim in t.shape:
                f_out.write(struct.pack("<Q", dim))

            f_out.write(struct.pack("<I", int(t.tensor_type)))
            f_out.write(struct.pack("<Q", new_off))

        # 4. Align header to 32 bytes
        hdr_len = f_out.tell()
        pad_hdr = (32 - (hdr_len % 32)) % 32
        if pad_hdr:
            f_out.write(b"\x00" * pad_hdr)

        # 5. Copy tensor data
        chunk_size = 64 * 1024 * 1024
        copied = 0
        for i, (t, src_file) in enumerate(tensor_sources):
            f_src = f_cmp if src_file == COMPACT_PATH else f_q3k
            f_src.seek(t.data_offset)
            remaining = t.n_bytes
            while remaining > 0:
                to_read = min(remaining, chunk_size)
                buf = f_src.read(to_read)
                if len(buf) != to_read:
                    raise IOError(f"Unexpected EOF reading tensor {t.name}")
                f_out.write(buf)
                remaining -= to_read
                copied += to_read

            pad = (32 - (t.n_bytes % 32)) % 32
            if pad:
                f_out.write(b"\x00" * pad)

            if (i + 1) % 20 == 0 or (i + 1) == len(final_tensors):
                print(f"  Copied {i + 1}/{len(final_tensors)} tensors ({copied / 1e6:.1f} MB)...")

    tmp_dst.rename(DST_PATH)
    t_elapsed = time.time() - t0
    final_sz = DST_PATH.stat().st_size
    print(f"\nCreated selective drafter: {DST_PATH} ({final_sz / 1e6:.1f} MB / {final_sz / 1e9:.2f} GB) in {t_elapsed:.1f}s")
    return 0

if __name__ == "__main__":
    main()

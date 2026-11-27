#!/usr/bin/env python3
"""Strip shared tensors (token_embd, output.weight) from DSpark GGUF drafter.

This reduces the drafter size from ~1.95 GB to ~0.78 GB so that both the 27B
main model and the DSpark drafter can fit completely inside 8 GB VRAM.
llama.cpp reuses the target model's embeddings (model_other.tok_embd) and
output projection (model_other.output).
"""
import struct
import sys
import time
from pathlib import Path

# Add cascade/src for patched ggufmeta
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))
import kaskad_plan.ggufmeta  # patches GGMLQuantizationType for Q2_0 (42)
from gguf import GGUFReader

SRC = Path(r"D:\LLM Models\Ternary-Bonsai-27B-dspark-Q4_1.gguf")
DST = Path(r"D:\LLM Models\Ternary-Bonsai-27B-dspark-dflash-Q4_1.gguf")

DROPPED_TENSORS = {"token_embd.weight", "output.weight"}


def optimize_dspark(src_path: Path = SRC, dst_path: Path = DST):
    if not src_path.exists():
        print(f"Error: Source file does not exist: {src_path}")
        return 1

    print(f"Reading DSpark drafter: {src_path}")
    print(f"Destination:            {dst_path}")
    print(f"Original size:          {src_path.stat().st_size / 1e9:.2f} GB")

    t_start = time.time()
    reader = GGUFReader(str(src_path))

    kept_tensors = []
    dropped_bytes = 0
    for t in reader.tensors:
        if t.name in DROPPED_TENSORS:
            print(f"  [DROP] {t.name:<25} ({t.n_bytes / 1e6:.1f} MB, type={t.tensor_type})")
            dropped_bytes += t.n_bytes
        else:
            kept_tensors.append(t)

    print(f"\nTensors: {len(reader.tensors)} -> {len(kept_tensors)} ({len(DROPPED_TENSORS)} dropped, {dropped_bytes / 1e6:.1f} MB saved)")

    # Calculate new data offsets
    cur_offset = 0
    tensor_offsets = []
    for t in kept_tensors:
        tensor_offsets.append(cur_offset)
        pad = (32 - (t.n_bytes % 32)) % 32
        cur_offset += t.n_bytes + pad

    total_data_size = cur_offset
    print(f"Total kept tensor data: {total_data_size / 1e6:.1f} MB ({total_data_size / 1e9:.2f} GB)")

    tmp_dst = dst_path.with_suffix(".tmp")
    if tmp_dst.exists():
        tmp_dst.unlink()

    with open(src_path, "rb") as f_in, open(tmp_dst, "wb") as f_out:
        # 1. Header prefix
        f_in.seek(0)
        magic = f_in.read(4)
        version = struct.unpack("<I", f_in.read(4))[0]
        n_tensors_orig, n_kv = struct.unpack("<QQ", f_in.read(16))

        f_out.write(magic)
        f_out.write(struct.pack("<I", version))
        f_out.write(struct.pack("<QQ", len(kept_tensors), n_kv))

        # 2. KV metadata (exact byte copy from source)
        # In GGUF, KV starts at offset 24, ends where first tensor info starts.
        # Find start of tensor info: reader.tensors[0] info starts after KV
        # Let's parse KV metadata offset range
        f_in.seek(24)
        for _ in range(n_kv):
            # read string key
            klen = struct.unpack("<Q", f_in.read(8))[0]
            f_in.seek(klen, 1)
            # read val type
            vtype = struct.unpack("<I", f_in.read(4))[0]
            # skip value
            def _skip(t):
                if t in (0, 1, 7): f_in.seek(1, 1)
                elif t in (2, 3): f_in.seek(2, 1)
                elif t in (4, 5, 6): f_in.seek(4, 1)
                elif t in (10, 11, 12): f_in.seek(8, 1)
                elif t == 8:
                    slen = struct.unpack("<Q", f_in.read(8))[0]
                    f_in.seek(slen, 1)
                elif t == 9:
                    st, sn = struct.unpack("<IQ", f_in.read(12))
                    for _ in range(sn): _skip(st)
                else:
                    raise ValueError(f"Unknown type {t}")
            _skip(vtype)

        kv_end = f_in.tell()
        f_in.seek(24)
        kv_bytes = f_in.read(kv_end - 24)
        f_out.write(kv_bytes)

        # 3. Write new tensor descriptors
        for t, new_off in zip(kept_tensors, tensor_offsets):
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

        print(f"Header size: {f_out.tell()} bytes")

        # 5. Copy tensor data in chunks
        chunk_size = 64 * 1024 * 1024  # 64 MB chunk
        copied = 0
        for i, t in enumerate(kept_tensors):
            f_in.seek(t.data_offset)
            remaining = t.n_bytes
            while remaining > 0:
                to_read = min(remaining, chunk_size)
                buf = f_in.read(to_read)
                if len(buf) != to_read:
                    raise IOError(f"Unexpected EOF reading tensor {t.name}")
                f_out.write(buf)
                remaining -= to_read
                copied += to_read

            pad = (32 - (t.n_bytes % 32)) % 32
            if pad:
                f_out.write(b"\x00" * pad)

            if (i + 1) % 20 == 0 or (i + 1) == len(kept_tensors):
                print(f"  Copied {i + 1}/{len(kept_tensors)} tensors ({copied / 1e6:.1f} MB)...")

    tmp_dst.rename(dst_path)
    t_elapsed = time.time() - t_start
    final_sz = dst_path.stat().st_size
    print(f"\nOptimization complete in {t_elapsed:.1f}s!")
    print(f"Optimized drafter: {dst_path} ({final_sz / 1e6:.1f} MB / {final_sz / 1e9:.2f} GB)")
    return 0


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else SRC
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else DST
    sys.exit(optimize_dspark(src, dst))

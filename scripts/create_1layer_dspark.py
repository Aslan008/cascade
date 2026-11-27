#!/usr/bin/env python3
"""Extract 1-layer ultra-light DSpark drafter from compact DSpark GGUF.

Retains only blk.0 + feature projection + Markov transition head.
Sets block_count = 1.
"""
import struct
import sys
import time
from pathlib import Path

# Add cascade/src for patched ggufmeta
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))
import kaskad_plan.ggufmeta
from gguf import GGUFReader

SRC = Path(r"D:\kaskad-turbo\Ternary-Bonsai-27B-dspark-compact.gguf")
DST = Path(r"D:\kaskad-turbo\Ternary-Bonsai-27B-dspark-1layer.gguf")

def create_1layer_dspark(src_path: Path = SRC, dst_path: Path = DST, target_block_count: int = 1):
    if not src_path.exists():
        print(f"Error: Source file does not exist: {src_path}")
        return 1

    print(f"Source:      {src_path} ({src_path.stat().st_size / 1e6:.1f} MB)")
    print(f"Destination: {dst_path}")
    print(f"Target block count: {target_block_count}")

    t_start = time.time()
    reader = GGUFReader(str(src_path))

    kept_tensors = []
    dropped_bytes = 0
    for t in reader.tensors:
        if t.name.startswith("blk."):
            # blk.<idx>.<name>
            parts = t.name.split(".")
            blk_idx = int(parts[1])
            if blk_idx < target_block_count:
                kept_tensors.append(t)
            else:
                dropped_bytes += t.n_bytes
        else:
            kept_tensors.append(t)

    print(f"Kept {len(kept_tensors)} / {len(reader.tensors)} tensors ({dropped_bytes / 1e6:.1f} MB saved)")

    # Calculate new data offsets
    cur_offset = 0
    tensor_offsets = []
    for t in kept_tensors:
        tensor_offsets.append(cur_offset)
        pad = (32 - (t.n_bytes % 32)) % 32
        cur_offset += t.n_bytes + pad

    total_data_size = cur_offset
    print(f"Total kept tensor data: {total_data_size / 1e6:.1f} MB")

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

        # 2. KV metadata parsing and rewriting block_count
        f_in.seek(24)
        for _ in range(n_kv):
            klen = struct.unpack("<Q", f_in.read(8))[0]
            kbytes = f_in.read(klen)
            kname = kbytes.decode("utf-8", errors="ignore")
            vtype = struct.unpack("<I", f_in.read(4))[0]

            f_out.write(struct.pack("<Q", klen))
            f_out.write(kbytes)
            f_out.write(struct.pack("<I", vtype))

            if kname in ("dflash.block_count", "dspark.block_count"):
                # uint32 value
                val = struct.unpack("<I", f_in.read(4))[0]
                print(f"  Rewrote KV '{kname}': {val} -> {target_block_count}")
                f_out.write(struct.pack("<I", target_block_count))
                continue

            def _copy_skip(t):
                if t in (0, 1, 7): f_out.write(f_in.read(1))
                elif t in (2, 3): f_out.write(f_in.read(2))
                elif t in (4, 5, 6): f_out.write(f_in.read(4))
                elif t in (10, 11, 12): f_out.write(f_in.read(8))
                elif t == 8:
                    slen_bytes = f_in.read(8)
                    f_out.write(slen_bytes)
                    slen = struct.unpack("<Q", slen_bytes)[0]
                    f_out.write(f_in.read(slen))
                elif t == 9:
                    st_bytes = f_in.read(4)
                    sn_bytes = f_in.read(8)
                    f_out.write(st_bytes)
                    f_out.write(sn_bytes)
                    st = struct.unpack("<I", st_bytes)[0]
                    sn = struct.unpack("<Q", sn_bytes)[0]
                    for _ in range(sn): _copy_skip(st)
                else:
                    raise ValueError(f"Unknown type {t}")

            _copy_skip(vtype)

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

        # 5. Copy tensor data in chunks
        chunk_size = 64 * 1024 * 1024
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

            if (i + 1) % 10 == 0 or (i + 1) == len(kept_tensors):
                print(f"  Copied {i + 1}/{len(kept_tensors)} tensors ({copied / 1e6:.1f} MB)...")

    tmp_dst.rename(dst_path)
    t_elapsed = time.time() - t_start
    final_sz = dst_path.stat().st_size
    print(f"\nExtraction complete in {t_elapsed:.1f}s!")
    print(f"Ultra-light drafter created: {dst_path} ({final_sz / 1e6:.1f} MB)")
    return 0

if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    dst = Path(f"D:\\kaskad-turbo\\Ternary-Bonsai-27B-dspark-{count}layer.gguf")
    create_1layer_dspark(SRC, dst, count)

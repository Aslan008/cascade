#!/usr/bin/env python3
"""Convert Ternary-Bonsai-27B from legacy Q2_0 group-128 to official Q2_g64 format.

This script converts the legacy g128 tensor layout (34 bytes / 128 elements)
to the official llama.cpp upstream group-64 layout (36 bytes / 128 elements)
by duplicating the fp16 scale for each 64-element block.

The original file is preserved read-only.
"""
import os
import struct
import sys
import time
from pathlib import Path
import numpy as np


def read_str(f):
    length = struct.unpack("<Q", f.read(8))[0]
    return f.read(length).decode("utf-8", errors="replace")


def skip_val(f, vtype):
    if vtype in (0, 1, 7):
        f.seek(1, os.SEEK_CUR)
    elif vtype in (2, 3):
        f.seek(2, os.SEEK_CUR)
    elif vtype in (4, 5, 6):
        f.seek(4, os.SEEK_CUR)
    elif vtype in (10, 11, 12):
        f.seek(8, os.SEEK_CUR)
    elif vtype == 8:
        l = struct.unpack("<Q", f.read(8))[0]
        f.seek(l, os.SEEK_CUR)
    elif vtype == 9:
        st, n = struct.unpack("<IQ", f.read(12))
        for _ in range(n):
            skip_val(f, st)
    else:
        raise ValueError(f"Unknown val type {vtype}")


def convert_model(src_path: Path, dst_path: Path, chunk_blocks: int = 500_000):
    if not src_path.exists():
        print(f"Error: Source file does not exist: {src_path}")
        return 1

    if dst_path.exists():
        print(f"Error: Destination file already exists: {dst_path}")
        print("Please remove it or choose another destination.")
        return 1

    print(f"Source:      {src_path}")
    print(f"Destination: {dst_path}")
    print(f"Source size: {src_path.stat().st_size / 1e9:.2f} GB")

    t_start = time.time()

    with open(src_path, "rb") as f_in:
        magic = f_in.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Invalid magic {magic}")
        version = struct.unpack("<I", f_in.read(4))[0]
        n_tensors, n_kv = struct.unpack("<QQ", f_in.read(16))
        print(f"GGUF v{version}: {n_tensors} tensors, {n_kv} KV pairs")

        # Position at start of KV
        f_in.seek(24)
        for _ in range(n_kv):
            read_str(f_in)
            vtype = struct.unpack("<I", f_in.read(4))[0]
            skip_val(f_in, vtype)

        tensor_info_start = f_in.tell()
        print(f"Tensor info starts at offset: {tensor_info_start}")

        # Read tensor descriptors
        tensors = []
        for i in range(n_tensors):
            name_len_bytes = f_in.read(8)
            name_len = struct.unpack("<Q", name_len_bytes)[0]
            raw_name = f_in.read(name_len)
            name = raw_name.decode("utf-8", errors="replace")

            nd_bytes = f_in.read(4)
            n_dims = struct.unpack("<I", nd_bytes)[0]
            dims_bytes = f_in.read(n_dims * 8)
            dims = [struct.unpack("<Q", dims_bytes[j*8:(j+1)*8])[0] for j in range(n_dims)]

            dtype_bytes = f_in.read(4)
            dtype = struct.unpack("<I", dtype_bytes)[0]
            offset_bytes = f_in.read(8)
            orig_offset = struct.unpack("<Q", offset_bytes)[0]

            tensors.append({
                "name": name,
                "raw_name": raw_name,
                "n_dims": n_dims,
                "dims": dims,
                "dims_bytes": dims_bytes,
                "dtype": dtype,
                "orig_offset": orig_offset,
            })

        header_end = f_in.tell()
        data_start = (header_end + 31) // 32 * 32
        print(f"Header end: {header_end}, Data start: {data_start}")

        # Compute new offsets for all tensors
        cur_out_offset = 0
        for t in tensors:
            t["new_offset"] = cur_out_offset
            n_elems = 1
            for d in t["dims"]:
                n_elems *= d
            t["n_elems"] = n_elems

            if t["dtype"] == 0:  # F32
                t["size_in"] = n_elems * 4
                t["size_out"] = n_elems * 4
            elif t["dtype"] == 42:  # Q2_0: g128 in, g64 out
                assert n_elems % 128 == 0, f"Tensor {t['name']} n_elems {n_elems} not divisible by 128"
                t["size_in"] = (n_elems // 128) * 34
                t["size_out"] = (n_elems // 64) * 18
            else:
                raise ValueError(f"Unsupported dtype {t['dtype']} for tensor {t['name']}")

            pad_out = (32 - (t["size_out"] % 32)) % 32
            cur_out_offset += t["size_out"] + pad_out

        print(f"Total new data size: {cur_out_offset / 1e9:.2f} GB")
        print(f"Estimated final file size: {(data_start + cur_out_offset) / 1e9:.2f} GB")

        # Now write output file
        # We write to a temporary file first for safety
        tmp_dst = dst_path.with_suffix(".tmp")
        if tmp_dst.exists():
            tmp_dst.unlink()

        print(f"Writing converted model to temporary file: {tmp_dst} ...")
        with open(tmp_dst, "wb") as f_out:
            # 1. Copy original file header up to tensor descriptors
            f_in.seek(0)
            prefix = f_in.read(tensor_info_start)
            f_out.write(prefix)

            # 2. Write updated tensor descriptors with new offsets
            for t in tensors:
                f_out.write(struct.pack("<Q", len(t["raw_name"])))
                f_out.write(t["raw_name"])
                f_out.write(struct.pack("<I", t["n_dims"]))
                f_out.write(t["dims_bytes"])
                f_out.write(struct.pack("<I", t["dtype"]))
                f_out.write(struct.pack("<Q", t["new_offset"]))

            # 3. Write padding to data_start
            cur_pos = f_out.tell()
            assert cur_pos == header_end, f"Header size mismatch: {cur_pos} != {header_end}"
            pad_header = data_start - cur_pos
            if pad_header > 0:
                f_out.write(b"\x00" * pad_header)

            assert f_out.tell() == data_start, f"Data start mismatch: {f_out.tell()} != {data_start}"

            # 4. Stream and convert tensor data
            f_in.seek(data_start)
            chunk_size_in = chunk_blocks * 34

            total_tensors = len(tensors)
            bytes_written = 0
            last_report_time = time.time()

            for idx, t in enumerate(tensors):
                dtype = t["dtype"]
                size_in = t["size_in"]
                size_out = t["size_out"]

                if dtype == 0:
                    # Direct copy
                    rem = size_in
                    while rem > 0:
                        to_read = min(rem, 32 * 1024 * 1024)
                        b = f_in.read(to_read)
                        if len(b) != to_read:
                            raise IOError(f"Unexpected EOF reading tensor {t['name']}")
                        f_out.write(b)
                        rem -= to_read
                elif dtype == 42:
                    # Vectorized expansion: 34 bytes -> 36 bytes
                    rem = size_in
                    while rem > 0:
                        to_read = min(rem, chunk_size_in)
                        # Ensure to_read is multiple of 34
                        to_read = (to_read // 34) * 34
                        b = f_in.read(to_read)
                        if len(b) != to_read:
                            raise IOError(f"Unexpected EOF reading tensor {t['name']}")

                        raw = np.frombuffer(b, dtype=np.uint8).reshape(-1, 34)
                        n_blks = raw.shape[0]
                        out = np.empty((n_blks, 36), dtype=np.uint8)
                        d = raw[:, :2]
                        out[:, :2] = d
                        out[:, 2:18] = raw[:, 2:18]
                        out[:, 18:20] = d
                        out[:, 20:36] = raw[:, 18:34]

                        f_out.write(out.tobytes())
                        rem -= to_read

                # Padding in output
                pad_out = (32 - (size_out % 32)) % 32
                if pad_out:
                    f_out.write(b"\x00" * pad_out)

                # Padding in input
                pad_in = (32 - (size_in % 32)) % 32
                if pad_in:
                    f_in.seek(pad_in, os.SEEK_CUR)

                bytes_written += size_out + pad_out

                # Periodic progress report
                now = time.time()
                if now - last_report_time > 5 or idx == total_tensors - 1:
                    pct = (idx + 1) / total_tensors * 100
                    elapsed = now - t_start
                    speed_mb = (bytes_written / 1e6) / max(elapsed, 0.001)
                    print(f"Progress: [{idx+1}/{total_tensors}] ({pct:.1f}%) | "
                          f"Written: {bytes_written / 1e9:.2f} GB | "
                          f"Speed: {speed_mb:.1f} MB/s | "
                          f"Elapsed: {elapsed:.1f}s")
                    last_report_time = now

        # Rename temporary file to target
        print(f"Renaming {tmp_dst.name} -> {dst_path.name} ...")
        tmp_dst.rename(dst_path)

    t_total = time.time() - t_start
    final_size = dst_path.stat().st_size
    print(f"\nSUCCESS! Conversion completed in {t_total:.1f} seconds.")
    print(f"Output file: {dst_path} ({final_size / 1e9:.2f} GB)")
    return 0


if __name__ == "__main__":
    src = Path(r"D:\LLM Models\Ternary-Bonsai-27B-Q2_0.gguf")
    dst = Path(r"D:\LLM Models\Ternary-Bonsai-27B-Q2_g64.gguf")
    if len(sys.argv) > 1:
        src = Path(sys.argv[1])
    if len(sys.argv) > 2:
        dst = Path(sys.argv[2])
    sys.exit(convert_model(src, dst))

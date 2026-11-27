#!/usr/bin/env python3
"""Inject tokenizer metadata from Bonsai main model into DSpark drafter."""
import struct
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))
import kaskad_plan.ggufmeta
from gguf import GGUFReader

MAIN_PATH = Path(r"D:\LLM Models\Ternary-Bonsai-27B-Q2_g64.gguf")
DSPARK_PATH = Path(r"D:\LLM Models\Ternary-Bonsai-27B-dspark-Q4_1.gguf")
OUT_PATH = Path(r"D:\LLM Models\Ternary-Bonsai-27B-dspark-with-tok.gguf")

def main():
    print(f"Main model (for tokenizer): {MAIN_PATH}")
    print(f"DSpark drafter:            {DSPARK_PATH}")
    print(f"Output:                    {OUT_PATH}")

    t_start = time.time()
    reader_dspark = GGUFReader(str(DSPARK_PATH))
    tensors = reader_dspark.tensors
    print(f"DSpark tensors: {len(tensors)}")

    # 1. Read existing DSpark KV metadata (skip any dummy tokenizer)
    kv_list = []
    for f in reader_dspark.fields.values():
        if f.name.startswith("GGUF."):
            continue
        if f.name.startswith("tokenizer."):
            continue
        # Raw binary copy of field value
        # We read from file using field's offset/size
        pass

    # Better approach: parse and re-emit all fields
    # Read binary header of DSPARK to extract non-tokenizer KV pairs
    with open(DSPARK_PATH, "rb") as f_d:
        f_d.seek(16)
        nkv_d = struct.unpack("<Q", f_d.read(8))[0]
        for _ in range(nkv_d):
            klen = struct.unpack("<Q", f_d.read(8))[0]
            k = f_d.read(klen).decode("utf-8")
            vtype = struct.unpack("<I", f_d.read(4))[0]
            val_start = f_d.tell()

            def _skip(t):
                if t in (0, 1, 7): f_d.seek(1, 1)
                elif t in (2, 3): f_d.seek(2, 1)
                elif t in (4, 5, 6): f_d.seek(4, 1)
                elif t in (10, 11, 12): f_d.seek(8, 1)
                elif t == 8:
                    slen = struct.unpack("<Q", f_d.read(8))[0]
                    f_d.seek(slen, 1)
                elif t == 9:
                    st, sn = struct.unpack("<IQ", f_d.read(12))
                    for _ in range(sn): _skip(st)

            _skip(vtype)
            val_end = f_d.tell()
            if not k.startswith("tokenizer."):
                f_d.seek(val_start)
                vdata = f_d.read(val_end - val_start)
                kv_list.append((k, vtype, vdata))
                f_d.seek(val_end)

    print(f"Kept {len(kv_list)} DSpark metadata fields")

    # 2. Extract tokenizer fields from MAIN model
    tok_count = 0
    with open(MAIN_PATH, "rb") as f_m:
        f_m.seek(16)
        nkv_m = struct.unpack("<Q", f_m.read(8))[0]
        for _ in range(nkv_m):
            klen = struct.unpack("<Q", f_m.read(8))[0]
            k = f_m.read(klen).decode("utf-8")
            vtype = struct.unpack("<I", f_m.read(4))[0]
            val_start = f_m.tell()

            def _skip_m(t):
                if t in (0, 1, 7): f_m.seek(1, 1)
                elif t in (2, 3): f_m.seek(2, 1)
                elif t in (4, 5, 6): f_m.seek(4, 1)
                elif t in (10, 11, 12): f_m.seek(8, 1)
                elif t == 8:
                    slen = struct.unpack("<Q", f_m.read(8))[0]
                    f_m.seek(slen, 1)
                elif t == 9:
                    st, sn = struct.unpack("<IQ", f_m.read(12))
                    for _ in range(sn): _skip_m(st)

            _skip_m(vtype)
            val_end = f_m.tell()
            if k.startswith("tokenizer."):
                f_m.seek(val_start)
                vdata = f_m.read(val_end - val_start)
                kv_list.append((k, vtype, vdata))
                tok_count += 1
                f_m.seek(val_end)

    print(f"Injected {tok_count} tokenizer fields from main model")
    print(f"Total KV count: {len(kv_list)}")

    # 3. Calculate tensor offsets
    cur_offset = 0
    tensor_offsets = []
    for t in tensors:
        tensor_offsets.append(cur_offset)
        pad = (32 - (t.n_bytes % 32)) % 32
        cur_offset += t.n_bytes + pad

    # 4. Write new GGUF file
    tmp_out = OUT_PATH.with_suffix(".tmp")
    with open(DSPARK_PATH, "rb") as f_in, open(tmp_out, "wb") as f_out:
        f_out.write(b"GGUF")
        f_out.write(struct.pack("<I", 3))
        f_out.write(struct.pack("<QQ", len(tensors), len(kv_list)))

        for k, vtype, vdata in kv_list:
            k_bytes = k.encode("utf-8")
            f_out.write(struct.pack("<Q", len(k_bytes)) + k_bytes)
            f_out.write(struct.pack("<I", vtype))
            f_out.write(vdata)

        # Tensor info
        for i, t in enumerate(tensors):
            name_bytes = t.name.encode("utf-8")
            f_out.write(struct.pack("<Q", len(name_bytes)) + name_bytes)
            f_out.write(struct.pack("<I", len(t.shape)))
            for dim in t.shape:
                f_out.write(struct.pack("<Q", dim))
            f_out.write(struct.pack("<I", int(t.tensor_type)))
            f_out.write(struct.pack("<Q", tensor_offsets[i]))

        # Align to 32 bytes before tensor binary data
        header_len = f_out.tell()
        pad_header = (32 - (header_len % 32)) % 32
        if pad_header > 0:
            f_out.write(b"\x00" * pad_header)

        # Copy tensor data chunks
        print("Copying tensor payloads...")
        chunk_size = 16 * 1024 * 1024
        for i, t in enumerate(tensors):
            f_in.seek(t.data_offset)
            remaining = t.n_bytes
            while remaining > 0:
                to_read = min(remaining, chunk_size)
                f_out.write(f_in.read(to_read))
                remaining -= to_read
            pad = (32 - (t.n_bytes % 32)) % 32
            if pad > 0:
                f_out.write(b"\x00" * pad)

    if OUT_PATH.exists():
        OUT_PATH.unlink()
    tmp_out.rename(OUT_PATH)
    print(f"Success! Created {OUT_PATH} ({OUT_PATH.stat().st_size / 1e9:.2f} GB) in {time.time()-t_start:.1f}s")

if __name__ == "__main__":
    main()

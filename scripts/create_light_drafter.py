#!/usr/bin/env python3
"""Create ultra-lightweight DSpark drafter (1-layer) from compact DSpark.

Reduces drafter from 814 MB (6 layers) to ~387 MB (1 layer).
Reduces drafter forward pass latency from ~35 ms down to ~4-5 ms.
"""
import sys
import time
from pathlib import Path
import struct
import numpy as np

sys.path.insert(0, 'llama.cpp/gguf-py')
import gguf

SRC = Path(r"D:\kaskad-turbo\Ternary-Bonsai-27B-dspark-compact.gguf")
DST = Path(r"D:\kaskad-turbo\Ternary-Bonsai-27B-dspark-1layer.gguf")

def main():
    if not SRC.exists():
        print(f"Error: {SRC} does not exist")
        return 1

    print(f"Reading: {SRC} ({SRC.stat().st_size / 1e6:.1f} MB)")
    t0 = time.time()
    reader = gguf.GGUFReader(str(SRC))

    # Identify tensors to keep: all non-blk + only blk.0
    kept_tensors = []
    for t in reader.tensors:
        if t.name.startswith("blk."):
            if t.name.startswith("blk.0."):
                kept_tensors.append(t)
            else:
                # drop blk.1 .. blk.5
                pass
        else:
            kept_tensors.append(t)

    print(f"Keeping {len(kept_tensors)} / {len(reader.tensors)} tensors.")

    # Initialize GGUFWriter
    writer = gguf.GGUFWriter(path=str(DST), arch="dspark")

    # Copy metadata, modifying block_count
    for k, field in reader.fields.items():
        if k in ("general.architecture", "GGUF.version", "GGUF.tensor_count", "GGUF.kv_count"):
            continue
        
        # Read value
        val = field.contents() if hasattr(field, "contents") else None
        # Handle field types
        val_type = field.types[0] if field.types else None

        if k in ("dspark.block_count", "dflash.block_count"):
            print(f"Setting {k} = 1 (was {field.parts[field.data[0]][0]})")
            writer.add_uint32(k, 1)
            continue

        if val_type == gguf.GGUFValueType.STRING:
            writer.add_string(k, str(field.parts[field.data[0]], encoding="utf-8", errors="ignore"))
        elif val_type == gguf.GGUFValueType.UINT32:
            writer.add_uint32(k, int(field.parts[field.data[0]][0]))
        elif val_type == gguf.GGUFValueType.INT32:
            writer.add_int32(k, int(field.parts[field.data[0]][0]))
        elif val_type == gguf.GGUFValueType.FLOAT32:
            writer.add_float32(k, float(field.parts[field.data[0]][0]))
        elif val_type == gguf.GGUFValueType.BOOL:
            writer.add_bool(k, bool(field.parts[field.data[0]][0]))
        elif val_type == gguf.GGUFValueType.ARRAY:
            arr_type = field.types[1]
            raw_data = field.parts[field.data[0]]
            if arr_type == gguf.GGUFValueType.UINT32:
                writer.add_array(k, [int(x) for x in raw_data])
            elif arr_type == gguf.GGUFValueType.INT32:
                writer.add_array(k, [int(x) for x in raw_data])
            elif arr_type == gguf.GGUFValueType.FLOAT32:
                writer.add_array(k, [float(x) for x in raw_data])
            elif arr_type == gguf.GGUFValueType.STRING:
                str_list = [str(x, encoding="utf-8", errors="ignore") if isinstance(x, (bytes, bytearray)) else str(x) for x in raw_data]
                writer.add_array(k, str_list)

    # Write tensors directly by copying raw bytes from source
    print("Writing tensors...")
    with open(SRC, "rb") as f_src:
        for t in kept_tensors:
            f_src.seek(t.data_offset)
            raw_data = f_src.read(t.n_bytes)
            writer.add_tensor_info(t.name, t.shape, t.tensor_type, raw_data_size=t.n_bytes)
            writer.add_tensor_data(t.name, raw_data)

    writer.close()
    t1 = time.time()
    print(f"Created {DST} ({DST.stat().st_size / 1e6:.1f} MB) in {t1 - t0:.2f} s")

if __name__ == "__main__":
    main()

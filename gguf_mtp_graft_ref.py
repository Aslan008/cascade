#!/usr/bin/env python3
"""GGUF MTP head grafting surgery: graft blk.N.* MTP tensors from a donor GGUF
into a target GGUF of the same architecture, and patch metadata in one pass.

Usage: python3 gguf_mtp_graft.py <target.gguf> <donor.gguf> <output.gguf>

The donor must have the same general.architecture as the target.
MTP tensors are identified as blk.{block_count}.* (the layer after the last block).

Patches:
  - {arch}.block_count: N -> N+1
  - {arch}.nextn_predict_layers: added = 1 (if not present)
"""
import struct, sys, os

target_path = sys.argv[1]
donor_path = sys.argv[2]
output_path = sys.argv[3]
ALIGN = 32

# GGUF quant block sizes (block_elements, block_bytes)
KQUANT = {10:(256,84), 11:(256,110), 12:(256,144), 13:(256,176), 14:(256,210), 15:(256,292)}
SIMPLE = {0:(1,4), 1:(1,2), 30:(1,2), 24:(1,1), 25:(1,2), 26:(1,4), 27:(1,8), 28:(1,8)}
BLOCK_Q = {8:(32,34), 2:(32,18), 3:(32,20), 6:(32,22), 7:(32,24), 9:(32,36)}

def tensor_data_size(qtype, dims):
    nelem = 1
    for d in dims: nelem *= d
    if qtype in KQUANT:
        be, bb = KQUANT[qtype]
        return (nelem // be) * bb
    elif qtype in SIMPLE:
        return nelem * SIMPLE[qtype][1]
    elif qtype in BLOCK_Q:
        be, bb = BLOCK_Q[qtype]
        return (nelem // be) * bb
    raise ValueError(f"unknown quant type {qtype}")

def ru32(fp): return struct.unpack("<I", fp.read(4))[0]
def ru64(fp): return struct.unpack("<Q", fp.read(8))[0]
def rstr(fp):
    n = ru64(fp); return fp.read(n).decode("utf-8","replace")

def skip_val(fp, vt):
    if vt in (0,1,7): fp.read(1)
    elif vt in (2,3): fp.read(2)
    elif vt in (4,5,6): fp.read(4)
    elif vt == 8: rstr(fp)
    elif vt == 9:
        et = ru32(fp); n = ru64(fp)
        if et == 8:
            for _ in range(n): rstr(fp)
        elif et in (0,1,7): fp.read(n)
        elif et in (2,3): fp.read(n*2)
        elif et in (4,5,6): fp.read(n*4)
        elif et == 28: fp.read(n*8)
    else: raise ValueError(f"skip type {vt}")

def enc_str(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b

def parse_header(path):
    fp = open(path, "rb")
    assert fp.read(4) == b"GGUF"
    version = ru32(fp)
    n_tensors = ru64(fp)
    n_kv = ru64(fp)
    kv_pairs = []
    arch = None
    for _ in range(n_kv):
        key = rstr(fp)
        vt = ru32(fp)
        val_start = fp.tell()
        if key == "general.architecture":
            arch = rstr(fp)
            kv_pairs.append((key, 8, enc_str(arch)))
        else:
            skip_val(fp, vt)
            val_end = fp.tell()
            fp.seek(val_start)
            val_raw = fp.read(val_end - val_start)
            fp.seek(val_end)
            kv_pairs.append((key, vt, val_raw))
    tensor_infos = []
    for _ in range(n_tensors):
        name = rstr(fp)
        n_dims = ru32(fp)
        dims = [ru64(fp) for _ in range(n_dims)]
        qtype = ru32(fp)
        offset = ru64(fp)
        tensor_infos.append((name, dims, qtype, offset))
    ti_end = fp.tell()
    data_start = (ti_end + ALIGN - 1) // ALIGN * ALIGN
    fp.close()
    return version, kv_pairs, tensor_infos, data_start, arch

# Parse both
print(f"Target: {target_path}")
tgt_ver, tgt_kv, tgt_ti, tgt_ds, tgt_arch = parse_header(target_path)
print(f"  arch={tgt_arch}, {len(tgt_ti)} tensors, {len(tgt_kv)} KV pairs")

print(f"Donor: {donor_path}")
_, src_kv, src_ti, src_ds, src_arch = parse_header(donor_path)
print(f"  arch={src_arch}, {len(src_ti)} tensors")

assert tgt_arch == src_arch, f"Architecture mismatch: {tgt_arch} vs {src_arch}"
assert tgt_arch is not None, "No general.architecture found in target"

# Find block_count in target
block_count = None
for key, vt, val in tgt_kv:
    if key == f"{tgt_arch}.block_count":
        block_count = struct.unpack("<I", val)[0]
assert block_count is not None, "No block_count found"
print(f"\nTarget block_count={block_count}")

# Find MTP tensors in donor
mtp_prefix = f"blk.{block_count}."
mtp_tensors = [t for t in src_ti if t[0].startswith(mtp_prefix)]
print(f"MTP tensors ({mtp_prefix}): {len(mtp_tensors)}")
assert len(mtp_tensors) > 0, f"No MTP tensors found with prefix {mtp_prefix}"

# Patch metadata
new_kv = []
has_nextn = False
for key, vt, val_raw in tgt_kv:
    if key == f"{tgt_arch}.block_count":
        new_kv.append((key, 4, struct.pack("<I", block_count + 1)))
        print(f"  KV: block_count {block_count} -> {block_count + 1}")
    elif key == f"{tgt_arch}.nextn_predict_layers":
        has_nextn = True
        new_kv.append((key, vt, val_raw))
    else:
        new_kv.append((key, vt, val_raw))
if not has_nextn:
    new_kv.append((f"{tgt_arch}.nextn_predict_layers", 4, struct.pack("<I", 1)))
    print(f"  KV: added nextn_predict_layers = 1")

# Calculate MTP tensor offsets
tgt_data_size = os.path.getsize(target_path) - tgt_ds
current_off = (tgt_data_size + ALIGN - 1) // ALIGN * ALIGN
mtp_packed = []
for name, dims, qtype, _ in mtp_tensors:
    current_off = (current_off + ALIGN - 1) // ALIGN * ALIGN
    tsize = tensor_data_size(qtype, dims)
    mtp_packed.append((name, dims, qtype, current_off, tsize))
    current_off += tsize

# Build output header
all_ti = list(tgt_ti) + [(n, d, q, o) for n, d, q, o, _ in mtp_packed]
header = b"GGUF" + struct.pack("<I", tgt_ver) + struct.pack("<Q", len(all_ti)) + struct.pack("<Q", len(new_kv))
kv_bytes = bytearray()
for key, vt, val_raw in new_kv:
    kv_bytes += enc_str(key) + struct.pack("<I", vt) + val_raw
ti_bytes = bytearray()
for name, dims, qtype, offset in all_ti:
    nb = name.encode("utf-8")
    ti_bytes += struct.pack("<Q", len(nb)) + nb
    ti_bytes += struct.pack("<I", len(dims))
    for d in dims: ti_bytes += struct.pack("<Q", d)
    ti_bytes += struct.pack("<I", qtype) + struct.pack("<Q", offset)

new_header_end = len(header) + len(kv_bytes) + len(ti_bytes)
new_data_start = (new_header_end + ALIGN - 1) // ALIGN * ALIGN
padding = new_data_start - new_header_end

print(f"\nWriting {output_path} ({len(all_ti)} tensors)...")
out = open(output_path, "wb")
out.write(header)
out.write(kv_bytes)
out.write(ti_bytes)
if padding: out.write(b"\x00" * padding)

# Copy target data
fp = open(target_path, "rb")
fp.seek(tgt_ds)
remaining = os.path.getsize(target_path) - tgt_ds
copied = 0
while remaining > 0:
    chunk = fp.read(min(remaining, 64*1024*1024))
    if not chunk: break
    out.write(chunk)
    copied += len(chunk)
    remaining -= len(chunk)
    if copied % (1024*1024*1024) < 64*1024*1024:
        print(f"  {copied/1e9:.1f} GB...", flush=True)
fp.close()

# Pad and append MTP data
pos = out.tell()
expected = new_data_start + ((tgt_data_size + ALIGN - 1) // ALIGN * ALIGN)
if pos < expected: out.write(b"\x00" * (expected - pos))

sfp = open(donor_path, "rb")
for name, dims, qtype, new_off, tsize in mtp_packed:
    pos = out.tell()
    target_pos = new_data_start + new_off
    if pos < target_pos: out.write(b"\x00" * (target_pos - pos))
    # Find source offset
    for sn, sd, sq, so in src_ti:
        if sn == name:
            sfp.seek(src_ds + so)
            out.write(sfp.read(tsize))
            break
sfp.close()
out.close()
print(f"Done! {output_path} ({os.path.getsize(output_path)/1e9:.2f} GB)")

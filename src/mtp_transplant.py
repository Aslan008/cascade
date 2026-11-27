"""Transplant the native Qwen3.6 MTP head (blk.64) into a local GGUF.

The donor's header (first 64 MiB) and tail (last ~451 MB with all blk.64
tensor data) are fetched separately via HTTP Range requests. This script:
  1) writes the tail into the padded stub at its native byte offset, making
     the stub a partially-valid GGUF whose blk.64 tensors are readable;
  2) assembles a new GGUF: all base-model tensors (raw copy) + donor blk.64
     tensors, with block_count 64 -> 65 and nextn_predict_layers = 1.
"""
import argparse
from pathlib import Path

import gguf
from gguf import GGUFReader, GGUFWriter

TAIL_OFFSET = 28_595_766_176  # byte offset of blk.64.attn_k.weight in donor


def patch_stub(stub: Path, tail: Path) -> None:
    size = tail.stat().st_size
    with open(stub, "r+b") as f:
        f.seek(TAIL_OFFSET)
        with open(tail, "rb") as t:
            while True:
                buf = t.read(1 << 24)
                if not buf:
                    break
                f.write(buf)
    print(f"patched stub with {size:,} tail bytes at offset {TAIL_OFFSET:,}")


def extract_head(stub: str, head_out: str) -> None:
    """Write a compact GGUF containing only the 15 blk.64 MTP tensors.

    Lets us delete the 29 GB padded donor stub and keep a ~0.45 GB reusable
    head for all future transplants.
    """
    donor = GGUFReader(stub)
    arch = donor.get_field("general.architecture").contents()
    extra = [t for t in donor.tensors if t.name.startswith("blk.64.")]
    assert len(extra) == 15, f"expected 15 MTP tensors, got {len(extra)}"
    writer = GGUFWriter(head_out, arch)
    for t in extra:
        writer.add_tensor_info(t.name, t.data.shape, t.data.dtype,
                               t.data.nbytes, t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for t in extra:
        writer.write_tensor_data(t.data, tensor_endianess=donor.endianess)
    writer.close()
    print(f"extracted {len(extra)} MTP tensors "
          f"({sum(int(t.n_bytes) for t in extra):,} bytes) -> {head_out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=r"D:\LLM Models\Qwen3.6-27B-Q3_K_S.gguf")
    ap.add_argument("--stub", default=r"D:\kaskad-turbo\mtp_donor_header.gguf")
    ap.add_argument("--head", default=r"D:\kaskad-turbo\mtp_head_q8.gguf",
                    help="compact GGUF with just the MTP head (blk.64)")
    ap.add_argument("--tail", default=r"D:\kaskad-turbo\mtp_tail_q8.bin")
    ap.add_argument("--out", default=r"D:\kaskad-turbo\Qwen3.6-27B-Q3_K_S-mtp.gguf")
    ap.add_argument("--skip-patch", action="store_true",
                    help="stub already contains the tail data")
    ap.add_argument("--extract-head", metavar="OUT",
                    help="write compact MTP head GGUF from the stub, then exit")
    args = ap.parse_args()

    if args.extract_head:
        extract_head(args.stub, args.extract_head)
        return

    if not args.skip_patch and not Path(args.head).exists():
        patch_stub(Path(args.stub), Path(args.tail))

    # Source of the MTP head: compact head file if present, else the big stub.
    head_src = args.head if Path(args.head).exists() else args.stub
    base = GGUFReader(args.base)
    donor = GGUFReader(head_src)
    print(f"MTP head source: {head_src}")

    arch = base.get_field("general.architecture").contents()
    writer = GGUFWriter(args.out, arch)

    # --- metadata: copy everything from base, bump block_count, add nextn ---
    for field in base.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        value = field.contents()
        if field.name == f"{arch}.block_count":
            print(f"{field.name}: {value} -> 65")
            value = 65
        writer.add_key_value(field.name, value, val_type, sub_type=sub_type)
    writer.add_key_value(f"{arch}.nextn_predict_layers", 1, gguf.GGUFValueType.UINT32)

    donor_extra = [t for t in donor.tensors if t.name.startswith("blk.64.")]
    print(f"donor blk.64 tensors: {len(donor_extra)} "
          f"({sum(int(t.n_bytes) for t in donor_extra):,} bytes)")
    assert len(donor_extra) == 15, "unexpected donor tensor count"

    # --- tensor infos: base first, then the MTP block ---
    for t in list(base.tensors) + donor_extra:
        writer.add_tensor_info(t.name, t.data.shape, t.data.dtype,
                               t.data.nbytes, t.tensor_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    n = 0
    for t in base.tensors:
        writer.write_tensor_data(t.data, tensor_endianess=base.endianess)
        n += 1
        if n % 200 == 0:
            print(f"  copied {n}/{len(base.tensors)} base tensors...")
    for t in donor_extra:
        writer.write_tensor_data(t.data, tensor_endianess=donor.endianess)
    writer.close()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

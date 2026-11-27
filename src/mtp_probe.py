"""Probe a remote MTP GGUF: download only the header, list extra tensors.

Downloads the first CHUNK bytes of the donor file via HTTP Range, pads the
local stub to the full advertised size (NTFS keeps the tail unallocated),
then parses it with GGUFReader (tensor data is lazy, header is enough).
"""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf import GGUFReader  # noqa: E402

URL = ("https://huggingface.co/froggeric/Qwen3.6-27B-MTP-GGUF/resolve/main/"
       "Qwen3.6-27B-Q8_0-mtp.gguf")
FULL_SIZE = 29_047_085_984
CHUNK = 64 * 1024 * 1024
STUB = Path(r"D:\kaskad-turbo\mtp_donor_header.gguf")

OUR_KINDS = {
    "attn_gate", "attn_k", "attn_k_norm", "attn_norm", "attn_output",
    "attn_q", "attn_q_norm", "attn_qkv", "attn_v", "ffn_down", "ffn_gate",
    "ffn_up", "post_attention_norm", "ssm_a", "ssm_alpha", "ssm_beta",
    "ssm_conv1d", "ssm_dt", "ssm_norm", "ssm_out",
}


def main():
    if not STUB.exists() or STUB.stat().st_size != FULL_SIZE:
        print(f"downloading first {CHUNK >> 20} MiB of donor header...")
        req = urllib.request.Request(URL, headers={"Range": f"bytes=0-{CHUNK - 1}"})
        with urllib.request.urlopen(req, timeout=600) as r, open(STUB, "wb") as f:
            while True:
                buf = r.read(1 << 22)
                if not buf:
                    break
                f.write(buf)
            got = f.tell()
            f.truncate(FULL_SIZE)
        print(f"got {got >> 20} MiB, padded to {FULL_SIZE}")

    reader = GGUFReader(STUB)
    print(f"tensors total: {len(reader.tensors)}")

    extra = []
    for t in reader.tensors:
        parts = t.name.split(".")
        kind = ".".join(parts[2:]).removesuffix(".weight").removesuffix(".bias") \
            if parts[0] == "blk" else t.name
        if parts[0] == "blk":
            k = parts[2] if len(parts) > 2 else "?"
            base = t.name.split(".", 2)[2].removesuffix(".weight").removesuffix(".bias")
            if base in OUR_KINDS:
                continue
        extra.append(t)

    print(f"\nextra tensors vs our file: {len(extra)}")
    total = 0
    for t in extra:
        nb = int(t.n_bytes)
        total += nb
        print(f"  {t.name:<48} type={t.tensor_type.name:<8} "
              f"shape={list(t.shape)} bytes={nb:,} offset={int(t.data_offset):,}")
    print(f"extra bytes total: {total:,} ({total / (1 << 20):.1f} MiB)")

    print("\nmetadata keys mentioning mtp/nextn/draft:")
    for key, field in reader.fields.items():
        kl = key.lower()
        if any(s in kl for s in ("mtp", "nextn", "draft", "speculative")):
            try:
                val = field.contents()
            except Exception as e:  # noqa: BLE001
                val = f"<unreadable: {e}>"
            print(f"  {key} = {val}")

    # also dump block_count etc. for sanity
    for key in ("general.architecture", "qwen35.block_count"):
        f = reader.get_field(key)
        if f is not None:
            print(f"  {key} = {f.contents()}")


if __name__ == "__main__":
    main()

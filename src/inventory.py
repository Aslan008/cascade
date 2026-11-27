"""Inventory GGUF models for the kaskad planner (phase 0.2).

Reads model metadata and tensor layout and writes bench/models.json.
Model files are opened strictly read-only (GGUFReader default mode).
"""
import json
import re
from pathlib import Path

from gguf import GGUFReader

try:
    from gguf import LlamaFileType
except ImportError:  # older gguf package without the enum
    LlamaFileType = None

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "bench" / "models.json"

MODELS = {
    "target": r"D:\LLM Models\Qwen3.6-27B-Q3_K_S.gguf",
    "draft": r"D:\LLM Models\Qwen3.5-0.8B.Q4_K_M.gguf",
}

QUANT_NAME_RE = re.compile(
    r"(IQ\d+_[A-Z0-9]+|Q\d+_K_[SML]|Q\d+_K|Q\d+_\d+|BF16|F16|F32)", re.I
)


def jsonable(v):
    """Convert numpy scalars/arrays coming from gguf to plain Python types."""
    if hasattr(v, "item") and not isinstance(v, (list, tuple, str)):
        try:
            return v.item()
        except (ValueError, TypeError):
            pass
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    return v


def field(reader, key):
    f = reader.get_field(key)
    return jsonable(f.contents()) if f is not None else None


def inventory(path_str):
    path = Path(path_str)
    reader = GGUFReader(path)  # mode='r' -> read-only mmap
    arch = field(reader, "general.architecture")

    def afield(suffix):
        return field(reader, f"{arch}.{suffix}")

    n_layer = afield("block_count")
    n_embd = afield("embedding_length")
    n_head = afield("attention.head_count")
    n_head_kv = afield("attention.head_count_kv")
    head_dim = afield("attention.key_length")
    if head_dim is None and n_embd and n_head:
        head_dim = n_embd // n_head

    vocab_size = afield("vocab_size")
    if vocab_size is None:
        f = reader.get_field("tokenizer.ggml.tokens")
        vocab_size = len(f.data) if f is not None else None

    quant_meta = None
    ft = field(reader, "general.file_type")
    if ft is not None:
        if LlamaFileType is not None:
            try:
                quant_meta = LlamaFileType(ft).name.replace("MOSTLY_", "", 1)
            except ValueError:
                quant_meta = f"unknown({ft})"
        else:
            quant_meta = f"file_type={ft}"

    m = QUANT_NAME_RE.search(path.name)
    quant_name = m.group(1) if m else None

    # Tensor byte accounting; the placement planner needs the ffn/attn split.
    groups = {
        "ffn_matrices": 0,  # ffn_up/gate/down -> CPU candidates
        "attn": 0,          # attn_* projections -> always GPU
        "norms": 0,
        "token_embd": 0,
        "output": 0,
        "other": 0,
    }
    ffn_per_block = [0] * int(n_layer or 0)
    blk_re = re.compile(r"^blk\.(\d+)\.(.+)$")
    for t in reader.tensors:
        nb = int(t.n_bytes)
        mb = blk_re.match(t.name)
        if mb:
            sub = mb.group(2)
            if re.match(r"ffn_(up|gate|down)", sub):
                groups["ffn_matrices"] += nb
                i = int(mb.group(1))
                if i < len(ffn_per_block):
                    ffn_per_block[i] += nb
            elif "norm" in sub:
                groups["norms"] += nb
            elif sub.startswith("attn_"):
                groups["attn"] += nb
            else:
                groups["other"] += nb
        elif t.name.startswith("token_embd"):
            groups["token_embd"] += nb
        elif t.name.startswith("output"):
            groups["output"] += nb
        else:
            groups["other"] += nb

    return {
        "path": str(path),
        "file_size_bytes": path.stat().st_size,
        "architecture": arch,
        "name": field(reader, "general.name"),
        "quant_from_name": quant_name,
        "quant_from_metadata": quant_meta,
        "n_layer": n_layer,
        "n_embd": n_embd,
        "n_head": n_head,
        "n_head_kv": n_head_kv,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "context_length": afield("context_length"),
        "tokenizer_model": field(reader, "tokenizer.ggml.model"),
        "tokenizer_pre": field(reader, "tokenizer.ggml.pre"),
        "n_tensors": len(reader.tensors),
        "tensor_bytes_total": sum(groups.values()),
        "tensor_bytes_by_group": groups,
        "ffn_bytes_per_block": ffn_per_block,
    }


def main():
    result = {}
    for role, p in MODELS.items():
        print(f"reading {role}: {p}")
        result[role] = inventory(p)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")

    t, d = result["target"], result["draft"]
    for k in ("tokenizer_model", "tokenizer_pre", "vocab_size"):
        if t.get(k) != d.get(k):
            print(
                f"WARNING: target/draft mismatch on {k}: "
                f"{t.get(k)} vs {d.get(k)} (speculative pairing may fail, see B5)"
            )


if __name__ == "__main__":
    main()

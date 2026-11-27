"""GGUF metadata and tensor accounting (read-only)."""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Prefer local llama.cpp/gguf-py if available (supports custom quants like PQ2_0)
_local_gguf_py = Path(__file__).resolve().parents[2] / "llama.cpp" / "gguf-py"
if _local_gguf_py.exists() and str(_local_gguf_py) not in sys.path:
    sys.path.insert(0, str(_local_gguf_py))

from gguf.constants import GGMLQuantizationType, GGML_QUANT_SIZES

# Register Q2_0 (42) and custom types if missing from installed gguf library
if not hasattr(GGMLQuantizationType, "Q2_0") and 42 not in GGMLQuantizationType._value2member_map_:
    def _missing_quant(cls, val):
        m = int.__new__(cls, val)
        if val == 42:
            m._name_ = "Q2_0"
            GGML_QUANT_SIZES[m] = (64, 18)
        elif val == 142:
            m._name_ = "PQ2_0"
            GGML_QUANT_SIZES[m] = (128, 34)
        else:
            m._name_ = f"TYPE_{val}"
        m._value_ = val
        cls._value2member_map_[val] = m
        return m
    GGMLQuantizationType._missing_ = classmethod(_missing_quant)
    GGML_QUANT_SIZES[GGMLQuantizationType(42)] = (64, 18)
    if hasattr(GGMLQuantizationType, "PQ2_0"):
        GGML_QUANT_SIZES[GGMLQuantizationType.PQ2_0] = (128, 34)

from gguf import GGUFReader

QUANT_NAME_RE = re.compile(
    r"(PQ\d+_[A-Z0-9]+|IQ\d+_[A-Z0-9]+|Q\d+_K_[SML]|Q\d+_K|Q\d+_\d+|BF16|F16|F32)", re.I
)
BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")
# MoE expert stacks (blk.N.ffn_up_exps.weight) — the routed experts, offload
# candidates.  Shared experts (ffn_*_shexp) are always active and small; they
# stay on GPU.  The router (ffn_gate_inp) is small -> "other" (GPU).
FFN_EXPS_RE = re.compile(r"ffn_(up|gate|down)_exps")
FFN_SHEXP_RE = re.compile(r"ffn_(up|gate|down)_shexp")
FFN_MATRIX_RE = re.compile(r"ffn_(up|gate|down)(?!_exps|_shexp|_inp)")


@dataclass
class ModelMeta:
    path: str
    file_size: int
    arch: str
    name: str | None
    quant: str | None
    n_layer: int  # main (decoder) blocks only, MTP/nextn blocks excluded
    n_embd: int | None
    n_head: int | None
    n_head_kv: int | None
    head_dim: int | None
    vocab_size: int | None
    ctx_train: int | None
    nextn_layers: int = 0  # trailing MTP blocks (qwen35.nextn_predict_layers)
    n_attn_layer: int = 0  # blocks with attention (less than n_layer in hybrid SSM/attn models)
    n_expert: int = 0       # MoE: total experts (0/1 = dense)
    n_expert_used: int = 0  # MoE: active experts per token
    groups: dict[str, int] = field(default_factory=dict)
    ffn_per_block: list[int] = field(default_factory=list)
    exps_per_block: list[int] = field(default_factory=list)  # MoE expert bytes/block
    shexp_per_block: list[int] = field(default_factory=list)  # shared expert bytes/block

    @property
    def is_moe(self) -> bool:
        return self.n_expert > 1

    @property
    def active_frac(self) -> float:
        """Fraction of expert weight actually read per token (1.0 for dense)."""
        if self.is_moe and self.n_expert_used:
            return self.n_expert_used / self.n_expert
        return 1.0

    @property
    def has_mtp(self) -> bool:
        return self.nextn_layers > 0

    @property
    def mtp_bytes(self) -> int:
        return self.groups.get("mtp_head", 0)

    @property
    def tensor_total(self) -> int:
        return sum(self.groups.values())

    @property
    def resident_bytes(self) -> int:
        """Bytes streamed per decoded token: everything except token_embd (row lookup)."""
        return self.tensor_total - self.groups.get("token_embd", 0)

    @property
    def ffn_total(self) -> int:
        return self.groups.get("ffn_matrices", 0)

    @property
    def offload_total(self) -> int:
        """Bytes of the offloadable FFN group: experts for MoE, dense FFN else.
        Shared experts (shexp) are NOT offloadable — always active, always GPU."""
        return self.groups.get("ffn_exps", 0) if self.is_moe else self.ffn_total

    @property
    def offload_per_block(self) -> list[int]:
        """Per-block offloadable FFN bytes (experts for MoE, dense FFN else)."""
        return self.exps_per_block if self.is_moe else self.ffn_per_block

    @property
    def shexp_total(self) -> int:
        """Total shared-expert bytes (always GPU, always active). 0 for dense."""
        return self.groups.get("shared_experts", 0)

    @property
    def gpu_mandatory_bytes(self) -> int:
        """Resident bytes that always live on GPU under the split (non-offload).
        Includes shared experts (always active, always GPU)."""
        return self.resident_bytes - self.offload_total


def _jsonable(v):
    if hasattr(v, "item") and not isinstance(v, (list, tuple, str)):
        try:
            return v.item()
        except (ValueError, TypeError):
            pass
    return v


def _field(reader: GGUFReader, key: str):
    f = reader.get_field(key)
    return _jsonable(f.contents()) if f is not None else None


def read_model(path_str: str | Path) -> ModelMeta:
    path = Path(path_str)
    reader = GGUFReader(path)  # mode='r' -> read-only mmap
    arch = _field(reader, "general.architecture")

    def afield(suffix: str):
        return _field(reader, f"{arch}.{suffix}")

    n_layer_total = int(afield("block_count") or 0)
    nextn_layers = int(afield("nextn_predict_layers") or 0)
    n_layer = n_layer_total - nextn_layers  # planner packs main blocks only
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

    groups = {
        "ffn_matrices": 0,   # dense FFN (up/gate/down)
        "ffn_exps": 0,       # MoE expert stacks (offload candidates)
        "shared_experts": 0, # MoE shared experts (always GPU, always active)
        "attn": 0,
        "norms": 0,
        "token_embd": 0,
        "output": 0,
        "mtp_head": 0,
        "other": 0,          # incl. MoE router ffn_gate_inp (small, GPU)
    }
    ffn_per_block = [0] * n_layer   # dense FFN bytes per block
    exps_per_block = [0] * n_layer  # MoE expert bytes per block
    shexp_per_block = [0] * n_layer # shared expert bytes per block
    blocks_with_attn: set[int] = set()
    for t in reader.tensors:
        nb = int(t.n_bytes)
        m = BLK_RE.match(t.name)
        if m:
            sub = m.group(2)
            i = int(m.group(1))
            if i >= n_layer:
                # trailing nextn/MTP block: lives on GPU, never split
                groups["mtp_head"] += nb
            elif FFN_EXPS_RE.match(sub):
                groups["ffn_exps"] += nb
                exps_per_block[i] += nb
            elif FFN_SHEXP_RE.match(sub):
                groups["shared_experts"] += nb
                shexp_per_block[i] += nb
            elif FFN_MATRIX_RE.match(sub):
                groups["ffn_matrices"] += nb
                ffn_per_block[i] += nb
            elif "norm" in sub:
                groups["norms"] += nb
            elif sub.startswith("attn_"):
                groups["attn"] += nb
                if "attn_k" in sub:
                    blocks_with_attn.add(i)
            else:
                groups["other"] += nb
        elif t.name.startswith("token_embd"):
            groups["token_embd"] += nb
        elif t.name.startswith("output"):
            groups["output"] += nb
        else:
            groups["other"] += nb

    m = QUANT_NAME_RE.search(path.name)
    n_attn_layer = len(blocks_with_attn) if blocks_with_attn else n_layer
    return ModelMeta(
        path=str(path),
        file_size=path.stat().st_size,
        arch=arch,
        name=_field(reader, "general.name"),
        quant=m.group(1) if m else None,
        n_layer=n_layer,
        n_attn_layer=n_attn_layer,
        n_embd=n_embd,
        n_head=n_head,
        n_head_kv=n_head_kv,
        head_dim=head_dim,
        vocab_size=vocab_size,
        ctx_train=afield("context_length"),
        nextn_layers=nextn_layers,
        n_expert=int(afield("expert_count") or 0),
        n_expert_used=int(afield("expert_used_count") or 0),
        groups=groups,
        ffn_per_block=ffn_per_block,
        exps_per_block=exps_per_block,
        shexp_per_block=shexp_per_block,
    )


def model_slug(path_or_name: str) -> str:
    """Filesystem-safe short name for per-model artifacts (configs, imatrix)."""
    stem = Path(path_or_name).stem
    return re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-")

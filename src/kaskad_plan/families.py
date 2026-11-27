"""Model-family recipes: per-architecture optimization hints.

The core optimizations are decided from GGUF metadata directly (placement from
tensor layout, MoE from expert_count, MTP from nextn tensors in the file). This
registry adds the knowledge that CANNOT be read from a file:
  - if the file lacks an MTP head, does this family have one published elsewhere?
  - if there's no MTP path, which small model is a good speculative draft?
  - family-specific caveats.

Recipes are matched by architecture string and/or model-name substrings. When
nothing matches we fall back to a generic dense/MoE recipe — placement and turbo
quant still apply; only the speculative hint is generic.
"""
from __future__ import annotations

from dataclasses import dataclass

from .ggufmeta import ModelMeta


@dataclass(frozen=True)
class Recipe:
    family: str
    turbo_ok: bool          # selective Q2_K of offloaded FFN is safe/supported
    mtp_available: bool     # a native MTP/nextn head exists for this family
    mtp_donor: str | None   # where to obtain it (HF repo), if not in the file
    draft_hint: str | None  # fallback speculative draft model (vocab must match)
    notes: str


# Ordered, most-specific first. Matchers are (arch_substr, name_substr) — any
# non-None field must appear (case-insensitive) in the model's arch/name.
_REGISTRY: list[tuple[str | None, str | None, Recipe]] = [
    (None, "bonsai", Recipe(
        family="Ternary Bonsai (PQ2_0)",
        turbo_ok=False, mtp_available=False, mtp_donor=None,
        draft_hint="not needed: 100% VRAM execution at ~29.4 tok/s",
        notes="Hybrid SSM + Attention architecture (48 SSM + 16 Attention layers). "
              "Native Ternary WGMMA CUDA kernels with 100% GPU VRAM execution on 8GB. "
              "TBQ3 KV cache requires only 12 KB/token, fitting 65,536 context in ~786 MiB VRAM.")),
    ("qwen3", "moe", Recipe(
        family="Qwen3.x MoE",
        turbo_ok=True, mtp_available=True,
        mtp_donor="search HF for a '<model>-MTP-GGUF' with nextn tensors",
        draft_hint="Qwen3-0.6B / Qwen3-1.7B (match tokenizer)",
        notes="MoE reads only active experts — great fit. Turbo quant targets "
              "expert stacks (ffn_*_exps) of CPU-resident layers; shared experts "
              "(shexp) stay at original quant. Speculation helps less on MoE "
              "(verification wakes more experts); MTP still best if available.")),
    ("qwen3", None, Recipe(
        family="Qwen3.x dense",
        turbo_ok=True, mtp_available=True,
        mtp_donor="froggeric/Qwen3.6-27B-MTP-GGUF (extract blk.N nextn head)",
        draft_hint="Qwen3-0.6B (recurrent draft-simple is slow; prefer MTP)",
        notes="Native MTP head transplantable — our main path (13.3 t/s).")),
    (None, "gemma", Recipe(
        family="Gemma",
        turbo_ok=True, mtp_available=False, mtp_donor=None,
        draft_hint="a smaller Gemma of the same generation (tokenizer match)",
        notes="No native MTP. Gemma is NOT recurrent, so a classic draft model "
              "via draft-simple can actually pay off here (unlike Qwen).")),
    (None, "glm", Recipe(
        family="GLM",
        turbo_ok=True, mtp_available=False, mtp_donor=None,
        draft_hint="a smaller GLM of the same family (verify tokenizer)",
        notes="Some GLM releases ship MTP; if the GGUF has nextn tensors it is "
              "auto-used. Otherwise placement + turbo quant apply.")),
    (None, "llama", Recipe(
        family="Llama-like",
        turbo_ok=True, mtp_available=False, mtp_donor=None,
        draft_hint="a small model with the SAME tokenizer (e.g. 1B of the family)",
        notes="Placement + turbo quant apply; speculation via a vocab-matched "
              "draft (draft-simple) if one exists.")),
]


def match(model: ModelMeta) -> Recipe:
    arch = (model.arch or "").lower()
    name = (model.name or "").lower()
    is_moe = model.is_moe
    for arch_sub, name_sub, rec in _REGISTRY:
        if arch_sub and arch_sub not in arch:
            continue
        if name_sub == "moe" and not is_moe:
            continue
        if name_sub and name_sub != "moe" and name_sub not in name and name_sub not in arch:
            continue
        return rec
    # generic fallback
    return Recipe(
        family="generic MoE" if is_moe else "generic dense",
        turbo_ok=True,  # turbo now supports both dense and MoE
        mtp_available=False, mtp_donor=None,
        draft_hint="any small model sharing this tokenizer",
        notes="Unknown family — placement always applies; turbo quant targets "
              "CPU-resident FFN (dense) or expert stacks (MoE); speculation only "
              "if the file already carries an MTP head or a vocab-matched draft exists.")


def speculation_advice(model: ModelMeta, rec: Recipe) -> str:
    """One-line, honest statement of the best available speculative path."""
    if model.has_mtp:
        return "native MTP head present in this file -> draft-mtp (auto-enabled)"
    if rec.mtp_available and rec.mtp_donor:
        return f"MTP head not in file but available: {rec.mtp_donor}"
    if rec.draft_hint:
        return f"no MTP for this family; speculative draft candidate: {rec.draft_hint}"
    return "no speculative path known; placement + turbo quant only"

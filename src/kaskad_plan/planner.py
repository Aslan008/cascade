"""VRAM budget, tensor placement and throughput prediction."""
from __future__ import annotations

from dataclasses import dataclass, field

from .ggufmeta import ModelMeta
from .hardware import HwProbe
from .rangeregex import ffn_cpu_pattern

MIB = 1 << 20
GB = 1e9  # decimal, matches calib.json bandwidths

# Defaults distilled from phase 0 (see calib.json / PHASE0_REPORT.md):
# CUDA VMM pool grows at runtime; N=20 OOMed with 663 MiB headroom, N=18 was
# stable with 910 MiB. Keep a 900 MiB reserve unless overridden.
DEFAULT_RUNTIME_RESERVE_MIB = 900
# Draft KV/compute/rs-checkpoints on top of its weights: bounded from below by
# the N=16+draft load OOM in phase 0 (recurrent draft checkpoints are costly).
DRAFT_EXTRA_MIB = 700
# Native MTP head (turbo phase): measured "[spec] MTP context is 162 MiB" plus
# two 150-MiB recurrent-state checkpoints (-ctxcp 2).
MTP_CTX_MIB = 170
MTP_CKPT_MIB = 300

KV_BYTES_PER_ELEM: dict[str, float] = {
    "q8_0": 1.0625,    # 8-bit + f16 scale per 32 elems (34/32)
    "q4_0": 0.5625,    # 4-bit + f16 scale per 32 elems (18/32)
    "q4_1": 0.625,     # 4-bit + f16 scale + f16 min per 32 elems (20/32)
    "q5_0": 0.6875,    # 5-bit + scale (22/32)
    "q5_1": 0.75,      # 5-bit + scale + min (24/32)
    "tbq3_0": 0.390625,  # TurboQuant 3.125-bit
    "tbq3": 0.390625,
    "f16": 2.0,
}


@dataclass
class Plan:
    n_layer: int
    n_gpu_tail: int
    cpu_lo: int | None
    cpu_hi: int | None
    ot_pattern: str | None
    ctx: int
    threads: int
    cpu_bytes: int
    gpu_bytes: int
    vram_breakdown_mib: dict[str, float]
    pred_tps: float
    pred_tps_spec: float | None
    naive_ngl: int | None
    pred_tps_naive: float | None
    is_moe: bool = False
    n_cpu_moe: int | None = None  # MoE: keep experts of first N layers on CPU
    kv_quant: str = "q8_0"
    warnings: list[str] = field(default_factory=list)


def kv_compute_overhead_mib(ctx: int, model: ModelMeta, calib: dict,
                            overheads: dict | None = None,
                            kv_quant: str = "q8_0") -> tuple[float, list[str]]:
    """Target-model KV cache + compute buffers as a function of ctx, in MiB.

    Priority: per-model measured registry (bench/model_overheads.json, written
    by kaskad-setup) -> phase-0 calibrated points -> metadata formula.
    KV part scales proportionally to bytes_per_elem(kv_quant) / bytes_per_elem("q8_0").
    """
    warnings: list[str] = []
    b_elem = KV_BYTES_PER_ELEM.get(kv_quant, 1.0625)
    b_ref = KV_BYTES_PER_ELEM["q8_0"]
    quant_scale = b_elem / b_ref

    entry = (overheads or {}).get(str(model.file_size))
    if entry and entry.get("points"):
        pts = sorted((int(c), float(m)) for c, m in entry["points"])
        if len(pts) == 1:
            c0, m0 = pts[0]
            slope = 0.033 * quant_scale
            est = m0 - (c0 * 0.033) + ctx * slope
        else:
            n = len(pts)
            sx = sum(c for c, _ in pts)
            sy = sum(m for _, m in pts)
            sxx = sum(c * c for c, _ in pts)
            sxy = sum(c * m for c, m in pts)
            denom = n * sxx - sx * sx
            slope = (n * sxy - sx * sy) / denom if denom else 0.033
            base_compute = (sy - slope * sx) / n
            est = base_compute + (slope * quant_scale) * ctx
        return max(est, 300.0), warnings

    vb = calib.get("vram_budget", {})
    calibrated_size = 12_358_727_904  # phase-0 target (Qwen3.6-27B Q3_K_S)
    p4, p8 = vb.get("kv_plus_compute_ctx4096_mib"), vb.get("kv_plus_compute_ctx8192_mib")
    if model.file_size == calibrated_size and p4 and p8:
        slope = (p8 - p4) / 4096.0
        base_compute = p4 - 4096.0 * slope
        est = base_compute + (slope * quant_scale) * ctx
        return max(est, 300.0), warnings
    # Unknown model: classic formula for KV on attention layers + compute buffer
    n_kv_layers = getattr(model, "n_attn_layer", 0) or model.n_layer
    if model.n_head_kv and model.head_dim:
        kv = 2 * n_kv_layers * ctx * model.n_head_kv * model.head_dim * b_elem / MIB
    else:
        kv = 2 * n_kv_layers * ctx * 1024 * b_elem / MIB
        warnings.append("KV estimated blindly: missing n_head_kv/head_dim metadata")
    compute = 500 + ctx * 0.01
    warnings.append(
        "model differs from the phase-0 calibrated one: KV/compute estimated "
        "by formula, not by measurement")
    return kv + compute, warnings


def predict_tps(cpu_bytes: int, gpu_bytes: int, calib: dict, naive: bool = False,
                bw_ram_factor: float = 1.0, extra_overhead_ms: float = 0.0) -> float:
    """Predict decode t/s from the bandwidth model.

    bw_ram_factor adjusts the effective CPU bandwidth for quant-type differences
    (IQ-quants are slower on CPU GEMV than K-quants).  extra_overhead_ms adds a
    fixed per-token overhead (e.g. MoE routing/dispatch).
    """
    md = calib["model_decode"]
    bw_ram = md["BW_ram_eff_GBs"] * bw_ram_factor
    bw_vram = md["BW_vram_eff_GBs"]
    if bw_ram <= 0 or bw_vram <= 0:
        raise ValueError(f"invalid bandwidths: ram={bw_ram}, vram={bw_vram}")
    t = (cpu_bytes / GB / bw_ram * 1000.0
         + gpu_bytes / GB / bw_vram * 1000.0
         + md["c0_ms"] + extra_overhead_ms)
    if naive:
        t += md.get("c0_naive_extra_ms", 0.0)
    if t <= 0:
        return 0.0
    return 1000.0 / t


def select_best_kv_quant(model: ModelMeta, draft: ModelMeta | None, ctx: int,
                         hw: HwProbe, calib: dict,
                         vram_reserve_mib: int | None = None,
                         threads: int | None = None,
                         overheads: dict | None = None,
                         enable_mtp: bool | None = None) -> str:
    """Pick the highest-precision KV quant that maximizes GPU layer residency.

    Keeps q8_0 when all layers already fit on GPU; otherwise switches to tbq3_0
    when doing so increases n_gpu_tail (avoiding slow CPU FFN/MoE offloading).
    """
    p_q8 = make_plan(
        model, draft, ctx, hw, calib,
        vram_reserve_mib=vram_reserve_mib,
        threads=threads,
        overheads=overheads,
        kv_quant="q8_0",
        enable_mtp=enable_mtp,
    )
    if p_q8.n_gpu_tail >= model.n_layer:
        return "q8_0"

    p_tbq3 = make_plan(
        model, draft, ctx, hw, calib,
        vram_reserve_mib=vram_reserve_mib,
        threads=threads,
        overheads=overheads,
        kv_quant="tbq3_0",
        enable_mtp=enable_mtp,
    )
    if p_tbq3.n_gpu_tail > p_q8.n_gpu_tail:
        return "tbq3_0"
    return "q8_0"


def make_plan(model: ModelMeta, draft: ModelMeta | None, ctx: int,
              hw: HwProbe, calib: dict,
              vram_reserve_mib: int | None = None,
              threads: int | None = None,
              overheads: dict | None = None,
              force_tail: int | None = None,
              kv_quant: str = "q8_0",
              enable_mtp: bool | None = None) -> Plan:
    if kv_quant == "auto":
        kv_quant = select_best_kv_quant(
            model, draft, ctx, hw, calib,
            vram_reserve_mib=vram_reserve_mib,
            threads=threads,
            overheads=overheads,
            enable_mtp=enable_mtp,
        )
    warnings: list[str] = []
    reserve = vram_reserve_mib if vram_reserve_mib is not None else DEFAULT_RUNTIME_RESERVE_MIB
    # Thread optimum: explicit arg -> per-model measured registry -> calib -> hw
    if threads is None and overheads:
        entry = overheads.get(str(model.file_size))
        if entry and entry.get("threads_opt"):
            threads = int(entry["threads_opt"])
    threads = threads or calib.get("threads_opt") or hw.cpu_threads

    if hw.vram_used_mib > 300:
        warnings.append(
            f"VRAM already in use: {hw.vram_used_mib} MiB — close GPU apps "
            "before launching, the plan assumes this stays allocated")

    overhead_mib, w = kv_compute_overhead_mib(ctx, model, calib, overheads, kv_quant=kv_quant)
    warnings += w

    draft_mib = 0.0
    if draft is not None:
        draft_mib = draft.tensor_total / MIB + DRAFT_EXTRA_MIB
        if ctx > 4096:
            warnings.append(
                "speculative configs were calibrated at ctx<=4096; with the "
                "draft resident the target tail shrinks and VRAM is tight")

    # Legacy callers (enable_mtp=None) assume MTP is active whenever the file has
    # nextn tensors; explicit enable_mtp=False frees both the runtime MTP
    # budget and the unused blk.N nextn weights (ignored by llama-server).
    use_mtp = model.has_mtp if enable_mtp is None else (enable_mtp and model.has_mtp)
    mtp_mib = float(MTP_CTX_MIB + MTP_CKPT_MIB) if use_mtp else 0.0
    unused_mtp_bytes = model.mtp_bytes if (model.has_mtp and not use_mtp) else 0
    mandatory_bytes = max(0, model.gpu_mandatory_bytes - unused_mtp_bytes)

    budget_mib = (hw.vram_free_mib - reserve - overhead_mib - draft_mib
                  - mtp_mib - mandatory_bytes / MIB)

    # Greedy tail packing from the last block downwards, over the OFFLOADABLE
    # FFN group (dense FFN, or MoE expert stacks) using actual per-block sizes.
    per_block = model.offload_per_block
    n_tail = 0
    used_tail_bytes = 0
    if budget_mib > 0:
        room = budget_mib * MIB
        for i in range(model.n_layer - 1, -1, -1):
            b = per_block[i]
            if used_tail_bytes + b > room:
                break
            used_tail_bytes += b
            n_tail += 1
    else:
        warnings.append(
            "VRAM budget for FFN tail is negative: mandatory tensors + KV + "
            "reserve already exceed free VRAM; consider smaller ctx")

    # A measured known-good tail (from a validated benchmark) overrides the
    # conservative greedy estimate — the formula over-budgets hybrid (Mamba+attn)
    # KV, so the measured depth is both safe and much faster.
    if force_tail is not None:
        n_tail = max(0, min(force_tail, model.n_layer))
        used_tail_bytes = sum(per_block[model.n_layer - n_tail:])

    cpu_blocks = model.n_layer - n_tail
    n_cpu_moe = None
    if cpu_blocks == 0:
        cpu_lo = cpu_hi = None
        ot = None  # everything fits on GPU, no override needed
    elif model.is_moe:
        # MoE: keep experts of the first cpu_blocks layers on CPU via the
        # native --n-cpu-moe flag (cleaner than an -ot regex over _exps).
        cpu_lo, cpu_hi = 0, cpu_blocks - 1
        ot = None
        n_cpu_moe = cpu_blocks
    else:
        cpu_lo, cpu_hi = 0, cpu_blocks - 1
        ot = ffn_cpu_pattern(cpu_lo, cpu_hi)

    cpu_bytes = sum(per_block[:cpu_blocks])
    gpu_bytes = max(0, model.resident_bytes - unused_mtp_bytes - cpu_bytes)

    # For MoE only the active experts are read per token: scale expert reads
    # (both CPU and GPU) by the active fraction for the speed prediction.
    # Shared experts (shexp) are always active and counted at full rate (they
    # live in gpu_mandatory_bytes, so they're already in gpu_bytes unscaled).
    pred_cpu, pred_gpu = cpu_bytes, gpu_bytes
    bw_ram_factor = 1.0
    moe_overhead_ms = 0.0
    if model.is_moe:
        warnings.append(
            f"MoE model ({model.n_expert} experts, {model.n_expert_used} active"
            f" = {model.active_frac*100:.0f}% of expert weight read per token) — "
            "offloading experts of first N layers via --n-cpu-moe")
        if model.shexp_total:
            warnings.append(
                f"shared experts ({model.shexp_total / MIB:.0f} MiB) always on GPU, "
                "always active — not offloaded")
        frac = model.active_frac
        gpu_exps = used_tail_bytes  # expert bytes resident on GPU
        pred_cpu = int(cpu_bytes * frac)
        pred_gpu = int((gpu_bytes - gpu_exps) + gpu_exps * frac)
        # IQ-quants are slower on CPU GEMV than the K-quants the model was
        # calibrated on; adjust the effective CPU bandwidth accordingly.
        quant_factors = calib.get("quant_cpu_bw_factor", {})
        bw_ram_factor = quant_factors.get(model.quant, 1.0)
        if bw_ram_factor != 1.0:
            warnings.append(
                f"CPU bandwidth adjusted by {bw_ram_factor:.2f} for {model.quant} "
                "quant (IQ-quants are slower on CPU GEMV than the calibrated Q3_K_S)")
        # MoE routing/dispatch adds a fixed per-token overhead.
        moe_overhead_ms = calib.get("moe_route_overhead_ms", 0.0)
    pred = predict_tps(pred_cpu, pred_gpu, calib,
                       bw_ram_factor=bw_ram_factor,
                       extra_overhead_ms=moe_overhead_ms)

    pred_spec = None
    if draft is not None:
        spec = calib.get("speculative", {})
        points = {p["n_max"]: p for p in spec.get("points", [])}
        speedup = points.get(2, {}).get("speedup_vs_base", 1.0)
        pred_spec = pred * speedup

    # Naive layer-offload equivalent (for Ollama, which cannot split tensors).
    naive_ngl = pred_naive = None
    if model.n_layer and model.resident_bytes:
        per_layer = (model.tensor_total - model.groups.get("token_embd", 0)
                     - model.groups.get("output", 0)) / model.n_layer
        per_layer_kv = overhead_mib * MIB / model.n_layer
        denom = per_layer + per_layer_kv
        if denom > 0:
            room = (hw.vram_free_mib - reserve) * MIB
            naive_ngl = max(0, min(model.n_layer, int(room / denom)))
            n_cpu_layers = model.n_layer - naive_ngl
            cpu_naive = per_layer * n_cpu_layers + model.groups.get("output", 0)
            # For MoE naive: apply active fraction to expert portion of CPU bytes
            # and the same quant/overhead corrections as the smart plan.
            naive_pred_cpu = cpu_naive
            if model.is_moe:
                exp_per_layer = model.groups.get("ffn_exps", 0) / model.n_layer
                naive_cpu_exps = exp_per_layer * n_cpu_layers
                naive_cpu_non_exps = cpu_naive - naive_cpu_exps
                naive_pred_cpu = int(naive_cpu_non_exps + naive_cpu_exps * model.active_frac)
            pred_naive = predict_tps(int(naive_pred_cpu),
                                     int(model.resident_bytes - cpu_naive),
                                     calib, naive=True,
                                     bw_ram_factor=bw_ram_factor,
                                     extra_overhead_ms=moe_overhead_ms)

    tail_label = "expert_tail_on_gpu" if model.is_moe else "ffn_tail_weights"
    breakdown = {
        "vram_free": float(hw.vram_free_mib),
        "mandatory_weights (attn+norms+output+other+shexp)": mandatory_bytes / MIB,
        tail_label: used_tail_bytes / MIB,
        "kv_plus_compute": overhead_mib,
        "draft_full": draft_mib,
        "mtp_ctx_checkpoints": mtp_mib,
        "runtime_reserve": float(reserve),
    }
    breakdown["headroom_left"] = (
        breakdown["vram_free"] - breakdown["mandatory_weights (attn+norms+output+other+shexp)"]
        - breakdown[tail_label] - breakdown["kv_plus_compute"]
        - breakdown["draft_full"] - breakdown["mtp_ctx_checkpoints"]
        - breakdown["runtime_reserve"])

    return Plan(
        n_layer=model.n_layer,
        n_gpu_tail=n_tail,
        cpu_lo=cpu_lo,
        cpu_hi=cpu_hi,
        ot_pattern=ot,
        ctx=ctx,
        threads=threads,
        cpu_bytes=cpu_bytes,
        gpu_bytes=gpu_bytes,
        vram_breakdown_mib=breakdown,
        pred_tps=pred,
        pred_tps_spec=pred_spec,
        naive_ngl=naive_ngl,
        pred_tps_naive=pred_naive,
        is_moe=model.is_moe,
        n_cpu_moe=n_cpu_moe,
        kv_quant=kv_quant,
        warnings=warnings,
    )

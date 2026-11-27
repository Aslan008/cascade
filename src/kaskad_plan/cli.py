"""kaskad-plan CLI: read GGUF -> probe hardware -> plan -> emit configs."""
from __future__ import annotations

import argparse
from pathlib import Path

from . import __version__
from .emit import write_configs
from .ggufmeta import read_model
from .hardware import load_calib, load_overheads, probe
from .planner import MIB, make_plan

ROOT = Path(__file__).resolve().parents[2]  # project root (src/kaskad_plan/..)
DEFAULT_OVERHEADS = ROOT / "bench" / "model_overheads.json"


def fmt_mib(x: float) -> str:
    return f"{x:8.0f} MiB"


def print_plan(model, plan) -> None:
    print(f"\n=== plan: {model.name or Path(model.path).name} "
          f"({model.quant}, {model.n_layer} layers) ===")
    kind = "experts" if model.is_moe else "ffn"
    rows = [
        ("token_embd (lookup)", "CPU", model.groups.get("token_embd", 0)),
        ("attn + norms + other", "GPU", model.gpu_mandatory_bytes
         - model.groups.get("output", 0) - model.shexp_total),
    ]
    if model.shexp_total:
        rows.append(("shared experts (shexp)", "GPU", model.shexp_total))
    rows.append(("output head", "GPU", model.groups.get("output", 0)))
    if plan.n_cpu_moe:
        rows.append((f"{kind} of layers 0..{plan.n_cpu_moe - 1} (--n-cpu-moe)",
                     "CPU", plan.cpu_bytes))
    elif plan.ot_pattern:
        rows.append((f"ffn blocks {plan.cpu_lo}..{plan.cpu_hi}", "CPU", plan.cpu_bytes))
    if plan.n_gpu_tail:
        tail_bytes = model.offload_total - plan.cpu_bytes
        rows.append((f"{kind} tail x{plan.n_gpu_tail} blocks", "GPU", tail_bytes))
    if model.has_mtp:
        rows.append(("MTP head (nextn)", "GPU", model.mtp_bytes))
    for name, dev, b in rows:
        print(f"  {name:<28} -> {dev:<4} {b / MIB:8.0f} MiB")

    print("\nVRAM budget:")
    for k, v in plan.vram_breakdown_mib.items():
        print(f"  {k:<44} {fmt_mib(v)}")

    print(f"\npredicted decode: {plan.pred_tps:.2f} t/s "
          f"(threads={plan.threads}, ctx={plan.ctx}, kv={plan.kv_quant})")
    if plan.pred_tps_spec:
        print(f"predicted with speculative draft (n_max=2): {plan.pred_tps_spec:.2f} t/s")
    if plan.naive_ngl is not None:
        print(f"naive fallback (Ollama): num_gpu {plan.naive_ngl} -> "
              f"~{plan.pred_tps_naive:.2f} t/s")
    if plan.ot_pattern:
        print(f"\n-ot pattern:\n  {plan.ot_pattern}")
    for w in plan.warnings:
        print(f"WARNING: {w}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="kaskad-plan",
        description="Tensor placement planner for dense LLMs on small-VRAM GPUs")
    ap.add_argument("--model", required=True, help="path to target GGUF")
    ap.add_argument("--draft", help="path to draft GGUF (enables speculative config)")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--kv-quant", choices=["auto", "q8_0", "tbq3_0", "q4_0", "q4_1", "q5_0", "q5_1", "f16"],
                    default="auto", help="KV cache quantization format (default: auto)")
    ap.add_argument("--vram-reserve", type=int, default=None,
                    help="runtime VRAM reserve in MiB (default: 1000, phase-0 lesson)")
    ap.add_argument("--threads", type=int, default=None,
                    help="CPU threads (default: calibrated optimum)")
    ap.add_argument("--calib", default=str(ROOT / "calib.json"))
    ap.add_argument("--out", default=str(ROOT / "configs"))
    ap.add_argument("--llama-dir", default=r"C:\llama")
    ap.add_argument("--koboldcpp-exe",
                    default=r"C:\Users\mshat\Downloads\koboldcpp (1).exe")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--version", action="version", version=__version__)
    args = ap.parse_args(argv)

    calib = load_calib(args.calib)
    print(f"kaskad-plan v{__version__}")
    print(f"reading model: {args.model}")
    model = read_model(args.model)
    draft = None
    if args.draft:
        print(f"reading draft: {args.draft}")
        draft = read_model(args.draft)
        if (model.vocab_size != draft.vocab_size):
            print(f"WARNING: vocab mismatch (target {model.vocab_size} vs "
                  f"draft {draft.vocab_size}) — speculative pairing may fail")

    hw = probe()
    print(f"hardware: VRAM {hw.vram_free_mib}/{hw.vram_total_mib} MiB free, "
          f"RAM {hw.ram_avail_mib}/{hw.ram_total_mib} MiB free, "
          f"{hw.cpu_threads} threads")

    plan = make_plan(model, draft, args.ctx, hw, calib,
                     vram_reserve_mib=args.vram_reserve, threads=args.threads,
                     overheads=load_overheads(DEFAULT_OVERHEADS),
                     kv_quant=args.kv_quant, enable_mtp=False)
    print_plan(model, plan)

    written = write_configs(args.out, plan, model, draft,
                            args.llama_dir, args.koboldcpp_exe, args.port)
    print("\nconfigs written:")
    for p in written:
        print(f"  {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

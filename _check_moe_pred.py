"""Check MoE prediction accuracy against the measured Ornith validate.log point."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))
from kaskad_plan.ggufmeta import read_model
from kaskad_plan.hardware import HwProbe, load_calib, load_overheads
from kaskad_plan.planner import make_plan

calib = load_calib(Path("calib.json"))
overheads = load_overheads(Path("bench/model_overheads.json"))
model = read_model(r"D:\LLM Models\Ornith-1.5-35B-A3B-IQ4_XS.gguf")

# Simulate the hardware at validation time: 7106 MiB free (from validate.log)
hw = HwProbe(vram_total_mib=8188, vram_used_mib=1082,
             ram_total_mib=24304, ram_avail_mib=19376, cpu_threads=20)

plan = make_plan(model, None, ctx=8192, hw=hw, calib=calib, overheads=overheads)
print(f"n_cpu_moe: {plan.n_cpu_moe}")
print(f"n_gpu_tail: {plan.n_gpu_tail}")
print(f"predicted t/s: {plan.pred_tps:.2f}")
print(f"actual t/s (validate.log): 38.77")
print(f"error: {(plan.pred_tps - 38.77) / 38.77 * 100:+.1f}%")
print()
print("VRAM breakdown:")
for k, v in plan.vram_breakdown_mib.items():
    print(f"  {k:50s}: {v:8.0f} MiB")
print()
print("Warnings:")
for w in plan.warnings:
    print(f"  {w}")
"""Verify kaskad-run picks up the known-good config for Ornith MoE."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))
from kaskad_plan.ggufmeta import read_model
from kaskad_plan.hardware import load_calib, load_overheads, probe, get_known_good
from kaskad_plan.planner import make_plan
from kaskad_run import build_server_cmd, PROFILES

ROOT = Path(__file__).resolve().parent
MODEL = r"D:\LLM Models\Ornith-1.5-35B-A3B-IQ4_XS.gguf"

calib = load_calib(ROOT / "calib.json")
overheads = load_overheads(ROOT / "bench" / "model_overheads.json")
model = read_model(MODEL)
hw = probe()

kg = get_known_good(overheads, model.file_size, 8192)
print(f"Known-good: {kg}")

force_tail = kg.get("n_gpu_tail") if kg else None
plan = make_plan(model, None, 8192, hw, calib, overheads=overheads, force_tail=force_tail)
print(f"Plan: n_cpu_moe={plan.n_cpu_moe}, threads={plan.threads}, pred={plan.pred_tps:.2f} t/s")

# Build the actual server command
cmd = build_server_cmd(r"C:\llama", model, plan, PROFILES["coding"]["sampler"], 8080)
print(f"\nServer command:")
print(" ".join(cmd))

# Also check batch profile
cmd_batch = build_server_cmd(r"C:\llama", model, plan, PROFILES["batch"]["sampler"], 8080,
                              n_parallel=PROFILES["batch"]["np"])
print(f"\nBatch command:")
print(" ".join(cmd_batch))
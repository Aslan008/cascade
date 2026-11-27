"""Save the measured best configs for Ornith to model_overheads.json."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))
from kaskad_plan.ggufmeta import read_model
from kaskad_plan.hardware import save_overhead_point, save_known_good

ROOT = Path(__file__).resolve().parent
OVERHEADS = ROOT / "bench" / "model_overheads.json"
MODEL = r"D:\LLM Models\Ornith-1.5-35B-A3B-IQ4_XS.gguf"

model = read_model(MODEL)
print(f"Model: {model.name}, file_size={model.file_size}")

# Save overhead point (measured VRAM overhead at ctx=8192)
# From validate.log: peak VRAM minus weights = overhead
# We'll use the measured value from the first validation run
save_overhead_point(OVERHEADS, model.file_size, "Ornith-1.5-35B-A3B",
                    8192, 617.0)  # from plan breakdown
print("Saved overhead point: ctx=8192, 617 MiB")

# Save known-good configs
# Single-stream champion: n_cpu_moe=30, t=16, 42.60 t/s
save_known_good(OVERHEADS, model.file_size, "Ornith-1.5-35B-A3B",
                8192, n_gpu_tail=10, tps=42.60)
print("Saved known-good: ctx=8192, n_gpu_tail=10 (n_cpu_moe=30), 42.60 t/s")

# Batch mode: n_cpu_moe=30, np=2, 54.99 t/s combined
# Store as a separate known-good with a note (batch throughput)
import json
data = json.loads(OVERHEADS.read_text(encoding="utf-8"))
entry = data[str(model.file_size)]
entry.setdefault("known_good", {})
entry["known_good"]["8192_batch"] = {
    "n_gpu_tail": 10, "tps": 54.99, "np": 2, "threads": 16,
    "note": "batch mode combined throughput (2 parallel slots)"
}
# Also store thread optimum
entry["threads_opt"] = 16
entry["n_cpu_moe_opt"] = 30
OVERHEADS.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
print("Saved batch config and thread optimum")
print(f"\nFinal entry:")
print(json.dumps(entry, indent=2, ensure_ascii=False))
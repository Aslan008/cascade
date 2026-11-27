"""Benchmark Ornith MoE model with different --n-cpu-moe values.

Measures actual decode t/s for each configuration by starting llama-server,
running a smoke test, and recording the result.
"""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from kaskad_plan.ggufmeta import read_model
from kaskad_plan.hardware import load_calib, load_overheads, probe, save_known_good
from kaskad_plan.planner import make_plan, MIB

MODEL = r"D:\LLM Models\Ornith-1.5-35B-A3B-IQ4_XS.gguf"
LLAMA_DIR = r"C:\llama"
PORT = 8096
CTX = 8192
THREADS = 12  # P-cores + HT, calibrated optimum

# Test different n_cpu_moe values around the planned optimum (30)
TEST_VALUES = [28, 30, 32, 34, 36, 38, 40]


def wait_health(port, timeout_s=300):
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if json.loads(r.read()).get("status") == "ok":
                    return True
        except OSError:
            pass
        time.sleep(2)
    return False


def smoke(port, n_predict=128):
    body = json.dumps({
        "prompt": "Напиши функцию сложения двух чисел на Python с докстрингом. Объясни каждый шаг.",
        "n_predict": n_predict, "temperature": 0, "seed": 1,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion", data=body,
        headers={"Content-Type": "application/json; charset=utf-8"})
    with urllib.request.urlopen(req, timeout=600) as r:
        data = json.loads(r.read())
        return data["timings"]["predicted_per_second"]


def bench(n_cpu_moe):
    """Start server with given --n-cpu-moe, run smoke test, return t/s."""
    cmd = [
        f"{LLAMA_DIR}\\llama-server.exe",
        "-m", MODEL, "-ngl", "99",
        "--n-cpu-moe", str(n_cpu_moe),
        "-fa", "on", "-c", str(CTX), "-np", "1",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "-t", str(THREADS),
        "--host", "127.0.0.1", "--port", str(PORT),
        "--no-warmup",
    ]
    log_path = ROOT / "bench" / "results" / f"moe_bench_ncpu{n_cpu_moe}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n--- n_cpu_moe={n_cpu_moe} ---")
    print(f"cmd: {' '.join(cmd[:6])} ...")
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            if not wait_health(PORT, timeout_s=180):
                print(f"  ERROR: server not ready, see {log_path}")
                return None
            # Warmup run (first run is slower)
            tps_warm = smoke(PORT, n_predict=32)
            print(f"  warmup: {tps_warm:.2f} t/s")
            # Measured run
            tps = smoke(PORT, n_predict=128)
            print(f"  measured: {tps:.2f} t/s")
            return tps
        except Exception as e:
            print(f"  ERROR: {e}")
            # Print last log lines
            for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-10:]:
                print(f"  LOG: {line}")
            return None
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
            time.sleep(3)  # let VRAM settle


def main():
    model = read_model(MODEL)
    calib = load_calib(ROOT / "calib.json")
    overheads = load_overheads(ROOT / "bench" / "model_overheads.json")
    hw = probe()
    plan = make_plan(model, None, CTX, hw, calib, overheads=overheads)
    print(f"Model: {model.name}, {model.n_layer} layers, {model.n_expert} experts, "
          f"{model.n_expert_used} active")
    print(f"Planned n_cpu_moe={plan.n_cpu_moe}, predicted {plan.pred_tps:.2f} t/s")
    print(f"Hardware: {hw.vram_free_mib} MiB free VRAM, {hw.cpu_threads} threads")

    results = {}
    for n in TEST_VALUES:
        tps = bench(n)
        if tps is not None:
            results[n] = tps

    print("\n=== Results ===")
    print(f"{'n_cpu_moe':>10} {'t/s':>8} {'pred':>8}")
    for n in sorted(results):
        pred = make_plan(model, None, CTX, hw, calib, overheads=overheads,
                         force_tail=model.n_layer - n).pred_tps
        print(f"{n:>10} {results[n]:>8.2f} {pred:>8.2f}")

    # Find best
    best_n = max(results, key=results.get)
    best_tps = results[best_n]
    print(f"\nBest: n_cpu_moe={best_n} -> {best_tps:.2f} t/s")

    # Save as known-good config
    save_known_good(ROOT / "bench" / "model_overheads.json",
                    model.file_size, model.name or "Ornith-1.5-35B-A3B",
                    CTX, n_gpu_tail=model.n_layer - best_n, tps=best_tps)
    print(f"Saved known-good config to bench/model_overheads.json")


if __name__ == "__main__":
    main()
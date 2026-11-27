"""
bench/bench_ornith_cdcl.py: Live Inference Benchmark of Ornith-1.5-35B with Physics-CDCL.

Compares:
1. Baseline: Ornith-1.5-35B + MTP (spec-cdcl-gate disabled)
2. CDCL Gate: Ornith-1.5-35B + MTP + Physics-CDCL sub-microsecond invariant verification
"""

import sys
import json
import time
import subprocess
import urllib.request
from pathlib import Path

MODEL_PATH = r"D:\kaskad-turbo\Ornith-1.5-35B-A3B-IQ4_XS-turbo-mtp.gguf"
SERVER_BIN = r"C:\Users\mshat\Desktop\cascade\llama.cpp\build\bin\Release\llama-server.exe"
PORT = 8098
THREADS = 14
N_CPU_MOE = 30
CTX = 8192
N_PREDICT = 128

PROMPT = "Реши логическую задачу: В ряд стоят три дома — красный, синий и зеленый. В них живут архитектор, математик и физик. Математик живет не в зеленом доме. Архитектор живет справа от математика. Физик не живет в красном доме. Кто в каком доме живет? Ответ дай четко с обоснованием."


def wait_server_ready(port: int, proc: subprocess.Popen, log_file: Path, timeout_s: int = 180) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + timeout_s
    t0 = time.time()
    last_print = t0
    while time.time() < deadline:
        if proc.poll() is not None:
            print(f"\n  [FATAL] llama-server terminated unexpectedly with exit code {proc.returncode}!")
            if log_file.exists():
                print("  --- Server Log Tail ---")
                lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
                for line in lines[-25:]:
                    print(f"  {line}")
                print("  -----------------------")
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        print(f" ready in {time.time() - t0:.1f}s!")
                        return True
        except Exception:
            pass
        if time.time() - last_print >= 5:
            print(".", end="", flush=True)
            last_print = time.time()
        time.sleep(0.5)
    print("\n  [ERROR] Server timed out.")
    return False


def run_inference(port: int, prompt: str, n_predict: int) -> dict:
    url = f"http://127.0.0.1:{port}/completion"
    payload = json.dumps({
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "seed": 42,
        "stream": False,
    }).encode("utf-8")

    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    total_time = time.perf_counter() - t0

    timings = res.get("timings", {})
    return {
        "content": res.get("content", ""),
        "predicted_n": timings.get("predicted_n", 0),
        "predicted_per_second": timings.get("predicted_per_second", 0.0),
        "prompt_per_second": timings.get("prompt_per_second", 0.0),
        "total_time_s": total_time,
    }


def test_configuration(enable_cdcl: bool) -> dict:
    mode_name = "Ornith-35B + MTP + Physics-CDCL" if enable_cdcl else "Ornith-35B + MTP Baseline"
    print(f"\n=======================================================")
    print(f"  Testing: {mode_name}")
    print(f"=======================================================")

    cmd = [
        SERVER_BIN,
        "-m", MODEL_PATH,
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "2",
        "-ngl", "99",
        "--n-cpu-moe", str(N_CPU_MOE),
        "-fa", "on",
        "-c", str(CTX),
        "-ctk", "tbq3",
        "-ctv", "tbq3",
        "-t", str(THREADS),
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--no-warmup",
    ]

    if enable_cdcl:
        cmd.append("--spec-cdcl-gate")
    else:
        cmd.append("--no-spec-cdcl-gate")

    log_file = Path(f"scratch/bench_ornith_cdcl_{'enabled' if enable_cdcl else 'disabled'}.log")
    log_file.parent.mkdir(parents=True, exist_ok=True)

    print(f"  Starting llama-server (log: {log_file.name})...", end="", flush=True)
    with open(log_file, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)

    try:
        if not wait_server_ready(PORT, proc, log_file, timeout_s=180):
            print("  [ERROR] Server failed to start or become ready in time!")
            return {}

        print("  Model loaded in VRAM/RAM! Running warmup...")
        run_inference(PORT, "Привет!", n_predict=16)

        # Benchmark query
        print(f"  Executing {N_PREDICT}-token generation...")
        metrics = run_inference(PORT, PROMPT, n_predict=N_PREDICT)
        print(f"  -> Decode Speed:  {metrics['predicted_per_second']:.2f} tokens/second")
        print(f"  -> Prompt Speed:  {metrics['prompt_per_second']:.2f} tokens/second")
        print(f"  -> Total Time:    {metrics['total_time_s']:.2f} seconds")
        print(f"  -> Sample output:\n{metrics['content'][:250]}...\n")
        return metrics
    finally:
        print("  Terminating test server...")
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        # Cooldown to allow Windows to cleanly reclaim ~15 GB physical memory
        print("  Waiting 6s for OS memory release...")
        time.sleep(6)
        if log_file.exists():
            log_content = log_file.read_text(encoding="utf-8", errors="replace")
            if "=== CDCL Speculative Gate Telemetry ===" in log_content:
                print("  Telemetry found in log:")
                for line in log_content.splitlines():
                    if "CDCL" in line or "Total Solves" in line or "SAT" in line or "UNSAT" in line or "Latency" in line:
                        print(f"    {line}")


def main():
    if not Path(MODEL_PATH).exists():
        print(f"Model not found at {MODEL_PATH}!")
        return

    print("#######################################################")
    print("  KASKAD CDCL + ORNITH-1.5-35B MOE INFERENCE BENCHMARK")
    print("#######################################################")

    # 1. Baseline
    base_metrics = test_configuration(enable_cdcl=False)

    # 2. With Physics-CDCL Gate
    cdcl_metrics = test_configuration(enable_cdcl=True)

    print("\n" + "=" * 65)
    print("               FINAL COMPARATIVE RESULTS               ")
    print("=" * 65)
    print(f"{'Configuration':<35} | {'Decode (t/s)':<12} | {'Prompt (t/s)':<12}")
    print("-" * 65)
    if base_metrics:
        print(f"{'Ornith-35B + MTP Baseline':<35} | {base_metrics.get('predicted_per_second', 0):<12.2f} | {base_metrics.get('prompt_per_second', 0):<12.2f}")
    if cdcl_metrics:
        print(f"{'Ornith-35B + MTP + Physics-CDCL':<35} | {cdcl_metrics.get('predicted_per_second', 0):<12.2f} | {cdcl_metrics.get('prompt_per_second', 0):<12.2f}")
    print("=" * 65)


if __name__ == "__main__":
    main()

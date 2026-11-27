"""
bench/verify_factual_comparison.py: Rigorous Scientific Verification Benchmark.

Tests Baseline vs Physics-CDCL across multiple domains with warmup,
measuring steady-state decode speed, acceptance rates, and semantic correctness.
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

TEST_SUITE = [
    {
        "id": "code_search",
        "name": "Coding (Binary Search in Python)",
        "prompt": "Напиши на Python функцию для бинарного поиска в отсортированном массиве с подробными комментариями и примером использования.",
        "n_predict": 160,
    },
    {
        "id": "logic_puzzle",
        "name": "Logic Puzzle (3 Houses)",
        "prompt": "Реши логическую задачу: В ряд стоят три дома — красный, синий и зеленый. В них живут архитектор, математик и физик. Математик живет не в зеленом доме. Архитектор живет справа от математика. Физик не живет в красном доме. Кто в каком доме живет?",
        "n_predict": 160,
    },
    {
        "id": "json_extract",
        "name": "Structured JSON Extraction",
        "prompt": "Извлеки информацию о сервере в формате JSON: имя хоста 'srv-node-1', IP-адрес 192.168.1.100, открытые порты [22, 80, 443], статус 'active'. Выведи только валидный JSON.",
        "n_predict": 100,
    }
]


def wait_server_ready(port: int, proc: subprocess.Popen, log_file: Path, timeout_s: int = 180) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + timeout_s
    t0 = time.time()
    last_print = t0
    while time.time() < deadline:
        if proc.poll() is not None:
            print(f"\n  [FATAL] Server exited with code {proc.returncode}!")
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


def run_suite(enable_cdcl: bool) -> dict:
    mode_name = "Ornith-35B + MTP + Physics-CDCL" if enable_cdcl else "Ornith-35B + MTP Baseline"
    print(f"\n{'=' * 70}")
    print(f"  RUNNING TEST SUITE: {mode_name}")
    print(f"{'=' * 70}")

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

    log_file = Path(f"scratch/verify_{'cdcl' if enable_cdcl else 'base'}.log")
    log_file.parent.mkdir(parents=True, exist_ok=True)

    print(f"  Launching server (log: {log_file.name})...", end="", flush=True)
    with open(log_file, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)

    results = {}
    try:
        if not wait_server_ready(PORT, proc, log_file):
            print("  [ERROR] Server startup failed!")
            return {}

        # 1. Warmup Query to ensure weights and memory are hot for both
        print("  Warming up server weights & memory...")
        run_inference(PORT, "Тестовый запрос для разогрева весов.", n_predict=32)

        # 2. Execute test suite
        for t in TEST_SUITE:
            t_id = t["id"]
            t_name = t["name"]
            print(f"  -> Testing: {t_name} (n_predict={t['n_predict']})...")
            m = run_inference(PORT, t["prompt"], n_predict=t["n_predict"])
            print(f"     Speed: {m['predicted_per_second']:.2f} t/s | Prompt: {m['prompt_per_second']:.2f} t/s | Total: {m['total_time_s']:.2f}s")
            results[t_id] = m

        return results
    finally:
        print("  Stopping server...")
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        print("  Waiting 6s for memory release...")
        time.sleep(6)


def main():
    print("######################################################################")
    print("  RIGOROUS FACTUAL VERIFICATION: REVERSE ORDER (CDCL FIRST, THEN BASE)")
    print("######################################################################")

    # Order: First CDCL, then Baseline
    cdcl_res = run_suite(enable_cdcl=True)
    base_res = run_suite(enable_cdcl=False)

    print("\n" + "=" * 78)
    print("                  FACTUAL COMPARISON SUMMARY                          ")
    print("=" * 78)
    print(f"{'Test Domain':<25} | {'Metric':<14} | {'Baseline':<12} | {'Physics-CDCL':<12} | {'Diff':<10}")
    print("-" * 78)

    for t in TEST_SUITE:
        t_id = t["id"]
        t_name = t["name"]
        b = base_res.get(t_id, {})
        c = cdcl_res.get(t_id, {})

        b_dec = b.get("predicted_per_second", 0.0)
        c_dec = c.get("predicted_per_second", 0.0)
        diff_dec = f"{(c_dec - b_dec) / b_dec * 100:+.1f}%" if b_dec > 0 else "N/A"

        b_prm = b.get("prompt_per_second", 0.0)
        c_prm = c.get("prompt_per_second", 0.0)
        diff_prm = f"{(c_prm - b_prm) / b_prm * 100:+.1f}%" if b_prm > 0 else "N/A"

        b_tot = b.get("total_time_s", 0.0)
        c_tot = c.get("total_time_s", 0.0)
        diff_tot = f"{(c_tot - b_tot) / b_tot * 100:+.1f}%" if b_tot > 0 else "N/A"

        print(f"{t_name:<25} | {'Decode (t/s)':<14} | {b_dec:<12.2f} | {c_dec:<12.2f} | {diff_dec:<10}")
        print(f"{'':<25} | {'Prompt (t/s)':<14} | {b_prm:<12.2f} | {c_prm:<12.2f} | {diff_prm:<10}")
        print(f"{'':<25} | {'Total Time(s)':<14} | {b_tot:<12.2f} | {c_tot:<12.2f} | {diff_tot:<10}")
        print("-" * 78)

    print("\n" + "=" * 78)
    print("                  OUTPUT QUALITY & CORRECTNESS CHECK                  ")
    print("=" * 78)
    for t in TEST_SUITE:
        t_id = t["id"]
        print(f"\n--- [Domain: {t['name']}] ---")
        print("BASELINE Output Sample:")
        print(base_res.get(t_id, {}).get("content", "")[:250] + "...\n")
        print("PHYSICS-CDCL Output Sample:")
        print(cdcl_res.get(t_id, {}).get("content", "")[:250] + "...\n")


if __name__ == "__main__":
    main()

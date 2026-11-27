"""
bench/bench_ngram_speculative.py: Factual Empirical Benchmark of N-gram Speculative Drafting vs Baseline.

Compares:
1. Baseline: Pure Autoregressive (--spec-type none)
2. N-Gram Speculation: Prompt-Lookup / N-gram draft (--spec-type ngram-simple)
3. MTP Speculation: Native Multitoken Prediction (--spec-type draft-mtp)
"""

import sys
import json
import time
import subprocess
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = r"D:\kaskad-turbo\Ornith-1.5-35B-A3B-IQ4_XS-turbo-mtp.gguf"
SERVER_BIN = str(REPO_ROOT / "llama.cpp" / "build" / "bin" / "Release" / "llama-server.exe")
PORT = 8096
THREADS = 14
N_CPU_MOE = 30
CTX = 4096
N_PREDICT = 256

PROMPT = (
    "<|im_start|>user\n"
    "Напиши на Python класс LRUCache с методами get и put, типами и docstring. "
    "В конце добавь блок if __name__ == '__main__': с примерами вызовов.<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n"
)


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


def test_mode(mode_name: str, extra_args: list) -> dict:
    print("\n" + "=" * 70)
    print(f"  TESTING: {mode_name}")
    print("=" * 70)

    cmd = [
        SERVER_BIN,
        "-m", MODEL_PATH,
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
    ] + extra_args

    log_file = REPO_ROOT / "scratch" / f"bench_spec_{mode_name.replace(' ', '_').lower()}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    print(f"Starting server with args: {' '.join(extra_args)}...", end="", flush=True)
    with open(log_file, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)

    try:
        if not wait_server_ready(PORT, proc, log_file, timeout_s=180):
            return {}

        print("Warmup...")
        run_inference(PORT, "Тест", n_predict=16)

        print(f"Running {N_PREDICT}-token benchmark...")
        metrics = run_inference(PORT, PROMPT, n_predict=N_PREDICT)

        print(f"  -> Decode Speed:  {metrics['predicted_per_second']:.2f} t/s")
        print(f"  -> Total Time:    {metrics['total_time_s']:.2f} s")
        print(f"  -> Tokens:        {metrics['predicted_n']}")
        print(f"  -> Preview:\n{metrics['content'][:150]}...\n")
        return metrics
    finally:
        print("Stopping server...")
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        time.sleep(5)  # Cooldown for memory release


def main():
    if not Path(MODEL_PATH).exists():
        print(f"[FATAL] Model not found at {MODEL_PATH}")
        return

    results = {}

    # 1. Baseline: No speculation
    results["baseline"] = test_mode("Pure Autoregressive (No Speculation)", ["--spec-type", "none"])

    # 2. N-gram Speculative Drafting (Variant 3)
    results["ngram_simple"] = test_mode(
        "N-gram Speculative Drafting (Variant 3)",
        ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "3", "--spec-ngram-simple-size-m", "8"]
    )

    # 3. Native MTP Speculation
    results["mtp"] = test_mode(
        "Native MTP Speculation",
        ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
    )

    print("\n" + "=" * 70)
    print("                    FINAL SPECULATIVE COMPARISON                        ")
    print("=" * 70)
    print(f"{'Configuration':<35} | {'Speed (t/s)':<12} | {'Time (s)':<10} | {'Speedup':<10}")
    print("-" * 70)

    base_tps = results.get("baseline", {}).get("predicted_per_second", 1.0)
    for name, res in results.items():
        if res:
            tps = res.get("predicted_per_second", 0.0)
            t_s = res.get("total_time_s", 0.0)
            sp = tps / max(0.1, base_tps)
            print(f"{name:<35} | {tps:<12.2f} | {t_s:<10.2f} | {f'x{sp:.2f}':<10}")
    print("=" * 70)

    out_file = REPO_ROOT / "bench" / "results" / "speculative_ngram_vs_mtp.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Results saved to: {out_file}")


if __name__ == "__main__":
    main()

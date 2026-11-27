"""Final tuning: threads around 16, and test longer context + batch mode."""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

MODEL = r"D:\LLM Models\Ornith-1.5-35B-A3B-IQ4_XS.gguf"
LLAMA_DIR = r"C:\llama"
PORT = 8096

TESTS = [
    # Thread fine-tuning at n_cpu_moe=30
    (30, 14, 8192, 1), (30, 16, 8192, 1), (30, 18, 8192, 1),
    # Longer context (more KV, less VRAM for experts)
    (30, 16, 16384, 1),
    # Batch mode (2 parallel slots)
    (30, 16, 8192, 2),
    # All experts on CPU (worst case for comparison)
    (40, 16, 8192, 1),
]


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


def smoke_batch(port, n_predict=128):
    """Send 2 concurrent requests for batch mode throughput."""
    import threading
    results = [None, None]
    def req(idx):
        body = json.dumps({
            "prompt": f"Напиши функцию номер {idx} сложения двух чисел на Python с докстрингом.",
            "n_predict": n_predict, "temperature": 0, "seed": idx + 1,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/completion", data=body,
            headers={"Content-Type": "application/json; charset=utf-8"})
        with urllib.request.urlopen(req, timeout=600) as r:
            results[idx] = json.loads(r.read())["timings"]["predicted_per_second"]
    threads = [threading.Thread(target=req, args=(i,)) for i in range(2)]
    for t in threads: t.start()
    for t in threads: t.join()
    return sum(r for r in results if r)  # combined throughput


def bench(n_cpu_moe, threads, ctx, np):
    cmd = [
        f"{LLAMA_DIR}\\llama-server.exe",
        "-m", MODEL, "-ngl", "99",
        "--n-cpu-moe", str(n_cpu_moe),
        "-fa", "on", "-c", str(ctx), "-np", str(np),
        "-ctk", "q8_0", "-ctv", "q8_0",
        "-t", str(threads),
        "--host", "127.0.0.1", "--port", str(PORT),
        "--no-warmup",
    ]
    tag = f"ncpu{n_cpu_moe}_t{threads}_ctx{ctx}_np{np}"
    log_path = ROOT / "bench" / "results" / f"moe_final_{tag}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n--- {tag} ---")
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            if not wait_health(PORT, timeout_s=180):
                print(f"  ERROR: server not ready")
                for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-5:]:
                    print(f"  LOG: {line}")
                return None
            smoke(PORT, n_predict=32)  # warmup
            if np > 1:
                tps = smoke_batch(PORT, n_predict=128)
                print(f"  batch throughput: {tps:.2f} t/s (np={np})")
            else:
                tps = smoke(PORT, n_predict=128)
                print(f"  measured: {tps:.2f} t/s")
            return tps
        except Exception as e:
            print(f"  ERROR: {e}")
            for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-5:]:
                print(f"  LOG: {line}")
            return None
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
            time.sleep(3)


def main():
    results = {}
    for n_cpu_moe, threads, ctx, np in TESTS:
        tag = f"ncpu{n_cpu_moe}_t{threads}_ctx{ctx}_np{np}"
        tps = bench(n_cpu_moe, threads, ctx, np)
        if tps is not None:
            results[tag] = tps

    print("\n=== Final Results ===")
    print(f"{'config':>35} {'t/s':>8}")
    for key in sorted(results, key=results.get, reverse=True):
        print(f"{key:>35} {results[key]:>8.2f}")

    best = max(results, key=results.get)
    print(f"\nBest: {best} -> {results[best]:.2f} t/s")


if __name__ == "__main__":
    main()
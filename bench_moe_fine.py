"""Fine-tune around the optimal n_cpu_moe=30 and test thread variations."""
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
CTX = 8192

# Fine-tune around 30, and test thread variations at the best n_cpu_moe
FINE_TESTS = [
    (29, 12), (30, 12), (31, 12),
    (30, 16), (30, 20), (30, 8), (30, 10),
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


def bench(n_cpu_moe, threads):
    cmd = [
        f"{LLAMA_DIR}\\llama-server.exe",
        "-m", MODEL, "-ngl", "99",
        "--n-cpu-moe", str(n_cpu_moe),
        "-fa", "on", "-c", str(CTX), "-np", "1",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "-t", str(threads),
        "--host", "127.0.0.1", "--port", str(PORT),
        "--no-warmup",
    ]
    tag = f"ncpu{n_cpu_moe}_t{threads}"
    log_path = ROOT / "bench" / "results" / f"moe_fine_{tag}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n--- n_cpu_moe={n_cpu_moe}, threads={threads} ---")
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            if not wait_health(PORT, timeout_s=180):
                print(f"  ERROR: server not ready")
                for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-5:]:
                    print(f"  LOG: {line}")
                return None
            smoke(PORT, n_predict=32)  # warmup
            tps = smoke(PORT, n_predict=128)
            print(f"  measured: {tps:.2f} t/s")
            return tps
        except Exception as e:
            print(f"  ERROR: {e}")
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
    for n_cpu_moe, threads in FINE_TESTS:
        key = f"ncpu{n_cpu_moe}_t{threads}"
        tps = bench(n_cpu_moe, threads)
        if tps is not None:
            results[key] = tps

    print("\n=== Fine-tune Results ===")
    print(f"{'config':>20} {'t/s':>8}")
    for key in sorted(results, key=results.get, reverse=True):
        print(f"{key:>20} {results[key]:>8.2f}")

    best = max(results, key=results.get)
    print(f"\nBest: {best} -> {results[best]:.2f} t/s")


if __name__ == "__main__":
    main()
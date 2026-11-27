"""
bench/bench_no_mtp.py: Measure Ornith-1.5-35B pure autoregressive generation (NO MTP).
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

cmd_pure = [
    SERVER_BIN,
    "-m", MODEL_PATH,
    "-ngl", "99",
    "--n-cpu-moe", "30",
    "-fa", "on",
    "-c", "8192",
    "-ctk", "tbq3",
    "-ctv", "tbq3",
    "-t", "14",
    "--host", "127.0.0.1",
    "--port", str(PORT),
    "--no-warmup",
]

print("Starting Pure Ornith (NO MTP, standard autoregressive)...")
proc = subprocess.Popen(cmd_pure, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(60):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.5)
    else:
        print("Failed to start server!")
        sys.exit(1)

    print("Server ready! Warming up...")
    warmup_payload = json.dumps({"prompt": "Привет!", "n_predict": 16, "temperature": 0.0}).encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", data=warmup_payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        pass

    prompt = "Напиши на Python функцию для бинарного поиска в отсортированном массиве с подробными комментариями и примером использования."
    payload = json.dumps({"prompt": prompt, "n_predict": 160, "temperature": 0.0}).encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", data=payload, headers={"Content-Type": "application/json"})
    
    t0 = time.perf_counter()
    with urllib.request.urlopen(req) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    
    timings = res.get("timings", {})
    tps = timings.get("predicted_per_second", 0.0)
    prompt_tps = timings.get("prompt_per_second", 0.0)
    print(f"Pure Ornith (NO MTP): Decode = {tps:.2f} t/s | Prompt = {prompt_tps:.2f} t/s | Total = {dt:.2f}s")
finally:
    proc.terminate()
    proc.wait()

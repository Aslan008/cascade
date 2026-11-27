"""Baseline benchmark (no MTP): same model, same prompts, same params."""
import requests, json, time

URL = "http://127.0.0.1:8081/v1/completions"

PROMPTS = [
    "Write a Python function to reverse a string.",
    "Explain the difference between TCP and UDP in three sentences.",
    "List the first 10 Fibonacci numbers and their sum.",
    "Write a haiku about autumn leaves.",
    "What is the time complexity of binary search? Explain briefly.",
]

def run_benchmark(label, num_warmup=2):
    results = []
    
    for i in range(num_warmup):
        payload = {"prompt": PROMPTS[0], "max_tokens": 64, "temperature": 0, "stream": False}
        try:
            requests.post(URL, json=payload, timeout=120)
        except:
            pass
    
    for i, prompt in enumerate(PROMPTS):
        payload = {"prompt": prompt, "max_tokens": 128, "temperature": 0, "stream": False}
        t0 = time.time()
        resp = requests.post(URL, json=payload, timeout=300)
        t1 = time.time()
        data = resp.json()
        
        timings = data.get("timings", {})
        tps = timings.get("predicted_per_second", 0)
        pp_tps = timings.get("prompt_per_second", 0)
        n_tokens = timings.get("predicted_n", 0)
        wall_time = t1 - t0
        
        results.append({
            "prompt_idx": i, "tps": tps, "pp_tps": pp_tps,
            "n_tokens": n_tokens, "wall_time": wall_time,
        })
        
        print(f"  [{label}] Prompt {i+1}: {tps:.2f} t/s, pp={pp_tps:.2f} t/s, "
              f"tokens={n_tokens}, wall={wall_time:.2f}s")
    
    tps_values = [r["tps"] for r in results]
    avg_tps = sum(tps_values) / len(tps_values) if tps_values else 0
    min_tps = min(tps_values) if tps_values else 0
    max_tps = max(tps_values) if tps_values else 0
    
    print(f"\n  [{label}] SUMMARY: avg={avg_tps:.2f} t/s, min={min_tps:.2f}, max={max_tps:.2f}")
    return {"label": label, "results": results, "avg_tps": avg_tps, "min_tps": min_tps, "max_tps": max_tps}

print("=== Baseline Benchmark (no MTP, 5 prompts, 128 tokens each) ===")
baseline_results = run_benchmark("Baseline")

with open("bench/results/baseline_mtp_model_benchmark.json", "w") as f:
    json.dump(baseline_results, f, indent=2)
print(f"\nResults saved to bench/results/baseline_mtp_model_benchmark.json")
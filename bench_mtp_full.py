"""Comprehensive MTP benchmark: multiple prompts, multiple runs, report stats."""
import requests, json, time, sys

URL = "http://127.0.0.1:8081/v1/completions"

PROMPTS = [
    "Write a Python function to reverse a string.",
    "Explain the difference between TCP and UDP in three sentences.",
    "List the first 10 Fibonacci numbers and their sum.",
    "Write a haiku about autumn leaves.",
    "What is the time complexity of binary search? Explain briefly.",
]

def run_benchmark(label, num_warmup=1):
    results = []
    
    # Warmup
    for i in range(num_warmup):
        payload = {"prompt": PROMPTS[0], "max_tokens": 64, "temperature": 0, "stream": False}
        try:
            requests.post(URL, json=payload, timeout=120)
        except:
            pass
    
    # Real runs
    for i, prompt in enumerate(PROMPTS):
        payload = {"prompt": prompt, "max_tokens": 128, "temperature": 0, "stream": False}
        t0 = time.time()
        resp = requests.post(URL, json=payload, timeout=300)
        t1 = time.time()
        data = resp.json()
        
        timings = data.get("timings", {})
        tps = timings.get("predicted_per_second", 0)
        pp_tps = timings.get("prompt_per_second", 0)
        draft_n = timings.get("draft_n", 0)
        draft_accepted = timings.get("draft_n_accepted", 0)
        n_tokens = timings.get("predicted_n", 0)
        wall_time = t1 - t0
        
        accept_rate = (draft_accepted / draft_n * 100) if draft_n > 0 else 0
        
        results.append({
            "prompt_idx": i,
            "tps": tps,
            "pp_tps": pp_tps,
            "draft_n": draft_n,
            "draft_accepted": draft_accepted,
            "accept_rate": accept_rate,
            "n_tokens": n_tokens,
            "wall_time": wall_time,
        })
        
        print(f"  [{label}] Prompt {i+1}: {tps:.2f} t/s, pp={pp_tps:.2f} t/s, "
              f"draft={draft_n} accepted={draft_accepted} ({accept_rate:.1f}%), "
              f"tokens={n_tokens}, wall={wall_time:.2f}s")
    
    # Summary
    tps_values = [r["tps"] for r in results]
    accept_values = [r["accept_rate"] for r in results if r["draft_n"] > 0]
    
    avg_tps = sum(tps_values) / len(tps_values) if tps_values else 0
    min_tps = min(tps_values) if tps_values else 0
    max_tps = max(tps_values) if tps_values else 0
    avg_accept = sum(accept_values) / len(accept_values) if accept_values else 0
    
    print(f"\n  [{label}] SUMMARY: avg={avg_tps:.2f} t/s, min={min_tps:.2f}, max={max_tps:.2f}, "
          f"avg_accept={avg_accept:.1f}%")
    
    return {"label": label, "results": results, "avg_tps": avg_tps, 
            "min_tps": min_tps, "max_tps": max_tps, "avg_accept": avg_accept}

# Run benchmark
print("=== MTP Benchmark (5 prompts, 128 tokens each) ===")
mtp_results = run_benchmark("MTP", num_warmup=2)

# Save results
with open("bench/results/mtp_benchmark.json", "w") as f:
    json.dump(mtp_results, f, indent=2)
print(f"\nResults saved to bench/results/mtp_benchmark.json")
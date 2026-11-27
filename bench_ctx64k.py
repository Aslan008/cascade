import requests, json, time

url = "http://127.0.0.1:8084/v1/completions"
prompts = [
    "Write a short story about a robot learning to paint.",
    "Explain quantum entanglement to a 10-year-old.",
    "Write a Python function to merge two sorted lists.",
]

results = []
for i, p in enumerate(prompts):
    t0 = time.time()
    r = requests.post(url, json={
        "model": "test",
        "prompt": p,
        "max_tokens": 128,
        "temperature": 0.7,
        "stream": False
    })
    elapsed = time.time() - t0
    data = r.json()
    tokens = data["usage"]["completion_tokens"]
    tps = tokens / elapsed
    results.append({"prompt_idx": i, "tps": round(tps, 2), "tokens": tokens, "elapsed": round(elapsed, 2)})
    print(f"  [{i}] {tokens} tokens, {tps:.2f} t/s ({elapsed:.1f}s)")

avg = sum(r["tps"] for r in results) / len(results)
print(f"\nAvg: {avg:.2f} t/s at 64K context (q4_0 KV cache)")
print(json.dumps(results, indent=2))
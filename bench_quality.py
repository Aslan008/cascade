"""Side-by-side quality comparison: sends identical prompts to llama-server and saves outputs."""
import json, time, urllib.request, sys

PORT = 8081
LABEL = sys.argv[1] if len(sys.argv) > 1 else "unknown"
OUTFILE = f"bench/results/quality_{LABEL}.json"

PROMPTS = [
    {
        "id": "reasoning",
        "prompt": "If a train leaves Moscow at 3 PM traveling at 120 km/h, and another train leaves Saint Petersburg at 3:30 PM traveling at 90 km/h toward Moscow (distance 650 km), at what time will they meet? Think step by step.",
        "max_tokens": 300,
    },
    {
        "id": "coding",
        "prompt": "Write a Python function that takes a list of integers and returns the longest increasing subsequence. Include type hints and a docstring.",
        "max_tokens": 350,
    },
    {
        "id": "creative",
        "prompt": "Write a short poem about a lighthouse keeper who discovers that the sea can speak. 4 stanzas, rhyming.",
        "max_tokens": 300,
    },
    {
        "id": "factual",
        "prompt": "Explain the difference between nuclear fusion and nuclear fission. Include where each occurs naturally and the energy output comparison.",
        "max_tokens": 300,
    },
    {
        "id": "math",
        "prompt": "Solve: find all real solutions to x^4 - 5x^2 + 6 = 0. Show your work.",
        "max_tokens": 250,
    },
    {
        "id": "instruction",
        "prompt": "Give me 3 practical tips for improving sleep quality, each with a brief explanation of why it works.",
        "max_tokens": 250,
    },
]

def send_prompt(prompt, max_tokens):
    payload = json.dumps({
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,  # greedy for reproducibility
        "top_p": 1.0,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/completion",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read())
    elapsed = time.time() - t0
    return {
        "text": data.get("content", ""),
        "tokens": data.get("tokens_predicted", 0),
        "elapsed": round(elapsed, 2),
        "tps": round(data.get("tokens_predicted", 0) / elapsed, 2) if elapsed > 0 else 0,
    }

def main():
    print(f"=== Quality Comparison: {LABEL} ===")
    results = []
    for p in PROMPTS:
        print(f"  [{LABEL}] {p['id']}...", end=" ", flush=True)
        try:
            r = send_prompt(p["prompt"], p["max_tokens"])
            print(f"{r['tokens']} tokens, {r['tps']} t/s")
            results.append({"id": p["id"], "prompt": p["prompt"], **r})
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({"id": p["id"], "prompt": p["prompt"], "text": f"ERROR: {e}"})
    
    with open(OUTFILE, "w", encoding="utf-8") as f:
        json.dump({"label": LABEL, "results": results}, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {OUTFILE}")

if __name__ == "__main__":
    main()
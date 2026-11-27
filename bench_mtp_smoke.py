"""Quick MTP smoke test: send a completion request and measure t/s."""
import requests, json, time, sys

url = "http://127.0.0.1:8081/v1/completions"
payload = {
    "prompt": "Write a Python function to reverse a string.",
    "max_tokens": 64,
    "temperature": 0,
    "stream": False,
}

print("Sending request...")
t0 = time.time()
resp = requests.post(url, json=payload, timeout=300)
t1 = time.time()
print(f"Response time: {t1 - t0:.2f}s")

data = resp.json()
print(f"Status: {resp.status_code}")

if "usage" in data:
    usage = data["usage"]
    print(f"Usage: {json.dumps(usage)}")

if "timings" in data:
    timings = data["timings"]
    print(f"Timings: {json.dumps(timings, indent=2)}")
    if "predicted_per_second" in timings:
        print(f"t/s: {timings['predicted_per_second']:.2f}")
    if "prompt_per_second" in timings:
        print(f"pp t/s: {timings['prompt_per_second']:.2f}")

# Also check for spec stats
if "stats" in data:
    print(f"Stats: {json.dumps(data['stats'], indent=2)}")

# Print first 200 chars of generated text
if "choices" in data and len(data["choices"]) > 0:
    text = data["choices"][0].get("text", "")
    print(f"Generated text (first 200 chars): {text[:200]}")

# Save full response
with open("bench/results/mtp_smoke_test.json", "w") as f:
    json.dump(data, f, indent=2)
print("Response saved to bench/results/mtp_smoke_test.json")
import urllib.request
import json
import time

url = "http://127.0.0.1:8080/v1/chat/completions"

# Create a ~3500 token prompt by repeating text
prompt = "Объясни подробно архитектуру трансформера и механизм внимания. " * 350

payload = {
    "messages": [
        {"role": "user", "content": prompt}
    ],
    "max_tokens": 16,
    "temperature": 0.0,
    "stream": False
}

data = json.dumps(payload).encode("utf-8")
req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json; charset=utf-8"})

t0 = time.perf_counter()
try:
    with urllib.request.urlopen(req, timeout=120) as response:
        t1 = time.perf_counter()
        res = json.loads(response.read().decode("utf-8"))
        dt = t1 - t0
        print(f"Success! Time: {dt:.2f}s")
        print(res.get("usage", {}))
except Exception as e:
    t1 = time.perf_counter()
    print(f"Failed after {t1 - t0:.2f}s: {e}")

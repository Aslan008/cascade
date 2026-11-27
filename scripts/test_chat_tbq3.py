import urllib.request
import json
import time

url = "http://127.0.0.1:8080/v1/chat/completions"
payload = {
    "messages": [
        {"role": "system", "content": "Ты полезный и умный AI-ассистент."},
        {"role": "user", "content": "Привет! Расскажи коротко в двух предложениях, как работает квантование нейросетей."}
    ],
    "max_tokens": 300,
    "temperature": 0.7,
    "stream": False
}

data = json.dumps(payload).encode("utf-8")
req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json; charset=utf-8"})

t0 = time.perf_counter()
try:
    with urllib.request.urlopen(req, timeout=60) as response:
        t1 = time.perf_counter()
        res_data = response.read().decode("utf-8")
        res_json = json.loads(res_data)
        msg = res_json["choices"][0]["message"]
        content = msg.get("content", "")
        reasoning = msg.get("reasoning_content", "")
        usage = res_json.get("usage", {})
        dt = t1 - t0
        comp_tokens = usage.get("completion_tokens", 0)
        speed = comp_tokens / dt if dt > 0 else 0
        print(f"Time: {dt:.2f} s")
        print(f"Tokens: {comp_tokens}")
        print(f"Speed: {speed:.2f} tok/s")
        if reasoning:
            print(f"Reasoning:\n{reasoning}\n")
        print(f"Response:\n{content}")
        print(f"Usage:\n{json.dumps(usage, indent=2)}")
except Exception as e:
    print(f"Error: {e}")

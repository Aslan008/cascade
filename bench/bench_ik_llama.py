import requests
import time
import json

url = "http://127.0.0.1:8082/v1/chat/completions"
payload = {
    "model": "qwen",
    "messages": [
        {"role": "user", "content": "Write a detailed essay about the history of computing, from the abacus to modern quantum computers. Include at least 500 words."}
    ],
    "max_tokens": 512,
    "temperature": 0.7,
    "stream": False
}

print("Sending request...")
start = time.time()
response = requests.post(url, json=payload)
elapsed = time.time() - start

data = response.json()
tokens = data["usage"]["completion_tokens"]
prompt_tokens = data["usage"]["prompt_tokens"]
tps = tokens / elapsed

print(f"Tokens: {tokens}")
print(f"Prompt tokens: {prompt_tokens}")
print(f"Time: {elapsed:.2f}s")
print(f"Speed: {tps:.2f} tok/s")
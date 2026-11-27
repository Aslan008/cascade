import urllib.request
import json
import time

url = "http://127.0.0.1:8080/v1/chat/completions"

def run_query(test_name, messages, max_tokens=600):
    payload = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.2,
        "stream": False
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json; charset=utf-8"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=90) as resp:
        t1 = time.perf_counter()
        res = json.loads(resp.read().decode("utf-8"))
        msg = res["choices"][0]["message"]
        content = msg.get("content", "")
        reasoning = msg.get("reasoning_content", "")
        usage = res.get("usage", {})
        dt = t1 - t0
        comp_toks = usage.get("completion_tokens", 0)
        speed = comp_toks / dt if dt > 0 else 0
        print(f"==================================================")
        print(f"TEST: {test_name}")
        print(f"Time: {dt:.2f}s | Tokens: {comp_toks} | Speed: {speed:.2f} tok/s")
        print(f"=== CONTENT OUTPUT ===\n{content}\n")
        return content

print("Running full answer completion...")

# 1. Math
run_query("1. Кур и кроликов", [
    {"role": "user", "content": "У фермера есть куры и кролики. Всего 35 голов и 94 ноги. Сколько кур и сколько кроликов? Дай четкий ответ и проверку."}
], max_tokens=600)

# 2. Needle In A Haystack
filler = "Квантовые вычисления используют кубиты вместо классических битов. " * 80
filler_mid = "\n[ВАЖНОЕ ПРИМЕЧАНИЕ: Секретный кодовый пароль проекта: Изумруд-9941]\n"
haystack = filler + filler_mid + filler
prompt_needle = f"Текст:\n{haystack}\n\nВопрос: Какой секретный кодовый пароль проекта упомянут в тексте? Ответь прямо и кратко."

run_query("2. Needle In Haystack Retrieval", [
    {"role": "user", "content": prompt_needle}
], max_tokens=500)

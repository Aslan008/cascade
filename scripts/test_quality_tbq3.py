import urllib.request
import json
import time

url = "http://127.0.0.1:8080/v1/chat/completions"

def run_query(test_name, messages, max_tokens=350):
    payload = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.1,
        "stream": False
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json; charset=utf-8"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as resp:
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
        if reasoning:
            print(f"--- Reasoning ---\n{reasoning}\n")
        print(f"--- Content ---\n{content}\n")
        return {
            "name": test_name,
            "speed": speed,
            "content": content,
            "reasoning": reasoning,
            "usage": usage
        }

print("Starting factual quality & long-context tests on TBQ3_0...")

# 1. Math & Step-by-Step Logic
run_query("1. Загадка про кур и кроликов (Math Logic)", [
    {"role": "user", "content": "У фермера есть куры и кролики. Всего 35 голов и 94 ноги. Сколько кур и сколько кроликов? Покажи пошаговое математическое решение и дай четкий ответ."}
])

# 2. Needle In A Haystack (2000 tokens long context retrieval)
filler = "Квантовые вычисления используют кубиты вместо классических битов. " * 80
filler_mid = "\n[ВАЖНОЕ ПРИМЕЧАНИЕ: Секретный кодовый пароль проекта: Изумруд-9941]\n"
haystack = filler + filler_mid + filler
prompt_needle = f"Проанализируй следующий текст и ответь на вопрос в конце:\n{haystack}\n\nВопрос: Какой секретный кодовый пароль проекта был упомянут в тексте? Ответь одним предложением."

run_query("2. Needle-In-A-Haystack на длинном контексте (2k+ tokens)", [
    {"role": "user", "content": prompt_needle}
], max_tokens=150)

# 3. Python Coding (Kadane Algorithm)
run_query("3. Генерация кода (Алгоритм Кадане на Python)", [
    {"role": "user", "content": "Напиши функцию на Python для нахождения максимальной суммы подмассива (алгоритм Кадане). Добавь аннотации типов, docstring и пример проверки."}
], max_tokens=300)

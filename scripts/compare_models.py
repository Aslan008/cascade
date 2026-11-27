#!/usr/bin/env python3
"""Side-by-side verification and empirical proof script.

Compares:
1. Baseline: D:\LLM Models\Ternary-Bonsai-27B-Q2_g64.gguf
2. Patched:  D:\LLM Models\Ternary-Bonsai-27B-Q2_patched.gguf

Runs identical prompts with identical server parameters, records:
- completion_tokens
- prompt_tokens
- finish_reason (stop vs length)
- reasoning length & content length
- repetition / cycle detection
- output samples
"""

import json
import subprocess
import time
import urllib.request
from pathlib import Path

LLAMA_SERVER = r"C:\Users\mshat\Desktop\cascade\llama.cpp\build\bin\Release\llama-server.exe"
TEMPLATE = r"C:\Users\mshat\Desktop\cascade\configs\qwen_chat_template.jinja"
MODELS = {
    "baseline": r"D:\LLM Models\Ternary-Bonsai-27B-Q2_g64.gguf",
    "patched":  r"D:\LLM Models\Ternary-Bonsai-27B-Q2_patched.gguf",
}

TEST_PROMPTS = [
    {
        "id": "math_quadratic",
        "name": "Math: Quadratic Equation Roots & Step-by-Step",
        "prompt": "Solve x^2 - 5x + 6 = 0. State the roots clearly and explain briefly.",
        "max_tokens": 1200,
    },
    {
        "id": "epistemic_logic",
        "name": "Logic: Epistemic Multi-Agent Deduction (4 Sages)",
        "prompt": (
            "Four perfectly rational sages (Alice, Bob, Carol, Dave) wear colored hats. Exactly three wear Red (Alice, Bob, Carol) "
            "and one wears Blue (Dave). Each sees the others' hats but not their own. Common knowledge: at least one hat is Red. "
            "Every 60 seconds, the moderator asks: 'Does anyone know their hat color?' Sages answer simultaneously. "
            "Explain what happens at Round 1, Round 2, Round 3, and Round 4. Who raises their hand and why?"
        ),
        "max_tokens": 1400,
    },
    {
        "id": "coding_kadane",
        "name": "Coding: Kadane Maximum Subarray Algorithm",
        "prompt": (
            "Write a Python function for the maximum subarray sum (Kadane's algorithm). "
            "Include type hints, a docstring, and a simple unit test assertion."
        ),
        "max_tokens": 800,
    },
]


def start_server(model_path: str, port: int = 8089):
    cmd = [
        LLAMA_SERVER,
        "-m", model_path,
        "-ngl", "99",
        "-c", "4096",
        "-fa", "on",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "-np", "1",
        "-t", "6",
        "--poll", "100",
        "--chat-template-file", TEMPLATE,
        "--temp", "0.0",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # Wait for health
    for _ in range(45):
        time.sleep(1)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as resp:
                if resp.status == 200:
                    return proc
        except Exception:
            pass
    proc.terminate()
    raise RuntimeError(f"Server failed to start for {model_path}")


def query_server(port: int, prompt: str, max_tokens: int):
    payload = {
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    dt = time.time() - t0

    choice = res["choices"][0]
    msg = choice["message"]
    reasoning = msg.get("reasoning_content", "")
    content = msg.get("content", "")
    usage = res.get("usage", {})
    finish_reason = choice.get("finish_reason", "")
    completion_tokens = usage.get("completion_tokens", 0)

    # Detect cycles / repetition in full text
    full_text = (reasoning + "\n" + content).strip()
    words = full_text.split()
    repetition_detected = False
    repetition_snippet = ""

    # Check 10-word phrase repeats
    if len(words) >= 40:
        for w_len in [8, 12, 16, 20]:
            seen = {}
            for i in range(len(words) - w_len):
                ngram = " ".join(words[i:i+w_len])
                if ngram in seen and (i - seen[ngram]) >= w_len:
                    # repeated non-overlapping phrase
                    count = seen.get(ngram + "_cnt", 1) + 1
                    seen[ngram + "_cnt"] = count
                    if count >= 3:
                        repetition_detected = True
                        repetition_snippet = ngram[:80]
                        break
                else:
                    seen[ngram] = i
            if repetition_detected:
                break

    return {
        "duration_sec": round(dt, 2),
        "completion_tokens": completion_tokens,
        "finish_reason": finish_reason,
        "reasoning_len": len(reasoning),
        "content_len": len(content),
        "repetition_detected": repetition_detected,
        "repetition_snippet": repetition_snippet,
        "reasoning_preview": reasoning[:300] + ("..." if len(reasoning) > 300 else ""),
        "content_preview": content[:400] + ("..." if len(content) > 400 else ""),
        "tokens_per_sec": round(completion_tokens / dt, 2) if dt > 0 else 0.0,
    }


def main():
    results = {}
    out_file = Path(r"C:\Users\mshat\Desktop\cascade\scratch\comparison_proof.json")

    for model_key, model_path in MODELS.items():
        print(f"\n=======================================================")
        print(f"Testing model: {model_key} -> {model_path}")
        print(f"=======================================================")
        proc = start_server(model_path, port=8089)
        model_results = []
        try:
            for t_item in TEST_PROMPTS:
                print(f"  Running test: {t_item['name']} (max_tokens={t_item['max_tokens']})...", end=" ", flush=True)
                res = query_server(8089, t_item["prompt"], t_item["max_tokens"])
                print(f"Done in {res['duration_sec']}s | Toks: {res['completion_tokens']} | Finish: {res['finish_reason']} | Speed: {res['tokens_per_sec']} t/s")
                model_results.append({
                    "test_id": t_item["id"],
                    "test_name": t_item["name"],
                    **res,
                })
        finally:
            proc.terminate()
            proc.wait()

        results[model_key] = model_results

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nComparison results written to {out_file}")


if __name__ == "__main__":
    main()

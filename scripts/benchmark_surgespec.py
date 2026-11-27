#!/usr/bin/env python3
"""
SurgeSpec Benchmark Suite
Сравнение трех конфигураций:
1. Sequential DSpark (Текущий чемпион без SurgeSpec)
2. SurgeSpec (Опережающий фантомный драфт)
3. SurgeSpec + AdaptiveWindow (Динамическое окно спекуляции)
"""
import subprocess
import time
import urllib.request
import json
import sys
from pathlib import Path

LLAMA_SERVER = r"c:\Users\mshat\Desktop\cascade\llama.cpp\build\bin\Release\llama-server.exe"
MAIN_MODEL = r"D:\LLM Models\Ternary-Bonsai-27B-Q2_g64.gguf"
DRAFT_MODEL = r"D:\kaskad-turbo\Ternary-Bonsai-27B-dspark-selective.gguf"
TEMPLATE = r"c:\Users\mshat\Desktop\cascade\configs\qwen_chat_template.jinja"
PORT = 8089

PROMPTS = [
    ("Warmup", "Привет!", 10),
    (
        "Dialogue & Theory",
        "Объясни простыми словами, что такое сингулярность в черной дыре и почему квантовая гравитация пытается ее разрешить.",
        150
    ),
    (
        "Advanced Python Code",
        "Напиши на Python класс для concurrent thread-safe очереди с приоритетами (PriorityQueue). "
        "Используй heapq и threading.Condition. Добавь методы put, get, task_done, join. "
        "Напиши качественный код с тайп-хинтами и docstrings.",
        300
    ),
    (
        "Philosophy & Creative",
        "Напиши короткую философскую притчу о времени, часах и реке.",
        150
    )
]

def run_query(prompt, n_pred):
    url = f"http://127.0.0.1:{PORT}/completion"
    payload = {
        "prompt": f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
        "n_predict": n_pred,
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 20,
        "stream": False
    }
    t_start = time.time()
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    wall_t = time.time() - t_start

    timings = res.get("timings", {})
    text = res.get("content", "")
    n_toks = timings.get("predicted_n", 0)
    engine_tps = timings.get("predicted_per_second", 0.0)
    wall_tps = n_toks / wall_t if wall_t > 0 else 0.0
    acc = timings.get("draft_n_accepted", 0)
    drafted = timings.get("draft_n", 0)
    acc_pct = (acc / drafted * 100.0) if drafted > 0 else 0.0

    return {
        "tokens": n_toks,
        "wall_time": wall_t,
        "engine_tps": engine_tps,
        "wall_tps": wall_tps,
        "acc_pct": acc_pct,
        "draft_accepted": acc,
        "draft_total": drafted,
        "preview": text[:120].replace("\n", " ")
    }

def benchmark_config(name, extra_flags):
    log_file = Path(f"scratch/bench_{name.lower().replace(' ', '_').replace('+', '_')}.log")
    cmd = [
        LLAMA_SERVER,
        "-m", MAIN_MODEL,
        "-ngl", "99",
        "--spec-draft-model", DRAFT_MODEL,
        "--spec-type", "draft-dspark",
        "--spec-draft-n-max", "2",
        "--spec-draft-ngl", "0",
        "--spec-draft-threads", "14",
        "--spec-draft-threads-batch", "14",
        "-c", "4096",
        "-fa", "on",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "-np", "1",
        "-t", "6",
        "--poll", "100",
        "--chat-template-file", TEMPLATE,
        "--temp", "0.7",
        "--top-p", "0.95",
        "--top-k", "20",
        "--host", "127.0.0.1",
        "--port", str(PORT)
    ] + extra_flags

    print(f"\n{'='*70}")
    print(f"Запуск сервера: {name}")
    print(f"Флаги: {' '.join(extra_flags)}")
    print(f"{'='*70}")

    with open(log_file, "wb") as log_f:
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)

    ready = False
    t0 = time.time()
    while time.time() - t0 < 60:
        if proc.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.5)

    if not ready:
        print(f"ОШИБКА: Сервер {name} не запустился!")
        proc.kill()
        proc.wait()
        return None

    results = []
    try:
        for task_name, prompt, n_pred in PROMPTS:
            print(f"  -> Тест: {task_name:<22} (n_pred={n_pred})...", end="", flush=True)
            res = run_query(prompt, n_pred)
            if task_name != "Warmup":
                results.append(res)
                print(f" Engine: {res['engine_tps']:>5.1f} tok/s | Wall: {res['wall_tps']:>5.1f} tok/s | Acc: {res['acc_pct']:>5.1f}%")
            else:
                print(" OK")
            time.sleep(0.5)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    avg_engine = sum(r["engine_tps"] for r in results) / len(results)
    avg_wall = sum(r["wall_tps"] for r in results) / len(results)
    avg_acc = sum(r["acc_pct"] for r in results) / len(results)

    print(f"  >> СРЕДНЕЕ: Engine: {avg_engine:.2f} tok/s | Wall: {avg_wall:.2f} tok/s | Acc: {avg_acc:.1f}%")
    return {
        "name": name,
        "avg_engine_tps": round(avg_engine, 2),
        "avg_wall_tps": round(avg_wall, 2),
        "avg_acc_pct": round(avg_acc, 1),
        "tasks": results
    }

def main():
    configs = [
        ("Sequential DSpark (Baseline)", ["--no-spec-surge", "--no-spec-adaptive"]),
        ("SurgeSpec", ["--spec-surge", "--no-spec-adaptive"]),
        ("SurgeSpec + AdaptiveWindow", ["--spec-surge", "--spec-adaptive"]),
    ]

    all_results = []
    for name, flags in configs:
        res = benchmark_config(name, flags)
        if res:
            all_results.append(res)
        time.sleep(2.0)

    print("\n" + "="*80)
    print("ИТОГОВАЯ СВОДНАЯ ТАБЛИЦА СРАВНЕНИЯ")
    print("="*80)
    print(f"{'Конфигурация':<35} | {'Engine TPS':>10} | {'Wall TPS':>10} | {'Acc %':>7} | {'Прирост vs Champ':>17}")
    print("-" * 80)

    base_engine = all_results[0]["avg_engine_tps"] if all_results else 1.0

    for r in all_results:
        diff_pct = ((r["avg_engine_tps"] / base_engine) - 1.0) * 100.0
        sign = "+" if diff_pct >= 0 else ""
        print(f"{r['name']:<35} | {r['avg_engine_tps']:>10.2f} | {r['avg_wall_tps']:>10.2f} | {r['avg_acc_pct']:>6.1f}% | {sign}{diff_pct:>15.1f}%")
    print("="*80)

    out_file = Path("scratch/surgespec_benchmark_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nРезультаты сохранены в: {out_file}")

if __name__ == "__main__":
    main()

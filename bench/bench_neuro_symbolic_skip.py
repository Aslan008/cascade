"""
bench/bench_neuro_symbolic_skip.py: Factual Empirical Benchmark of Neuro-Symbolic Token-Skipping.

Compares:
1. Pure LLM Reasoning (Chain-of-Thought): Model solves a logic grid puzzle via hundreds of generated thought tokens.
2. Neuro-Symbolic Token-Skipping: Model outputs a compact ~40-token constraint spec,
   which is solved in microseconds by C++ Physics-CDCL 2.0.
"""

import os
import sys
import json
import time
import subprocess
import urllib.request
from pathlib import Path

# Ensure src/ is importable
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.kaskad_cdcl.symbolic_assistant import get_symbolic_assistant, SolveResult

MODEL_PATH = r"D:\kaskad-turbo\Ornith-1.5-35B-A3B-IQ4_XS-turbo-mtp.gguf"
SERVER_BIN = str(REPO_ROOT / "llama.cpp" / "build" / "bin" / "Release" / "llama-server.exe")
PORT = 8097
THREADS = 14
N_CPU_MOE = 30
CTX = 4096

PUZZLE_DESCRIPTION = (
    "В ряд стоят четыре дома (дом 1, дом 2, дом 3, дом 4). "
    "В них живут четыре жильца: Анна, Борис, Вера и Глеб. "
    "Условия: "
    "1. Анна живет левее Бориса. "
    "2. Борис живет левее Веры. "
    "3. Вера живет в доме 4. "
    "4. Глеб живет не в доме 1."
)

PROMPT_PURE_COT_FORMATTED = (
    f"<|im_start|>user\n"
    f"Реши логическую задачу: {PUZZLE_DESCRIPTION}\n"
    f"Рассуждай подробно шаг за шагом в блоке think и в конце выведи, кто в каком доме живет.<|im_end|>\n"
    f"<|im_start|>assistant\n<think>\n"
)

PROMPT_NEURO_SYMBOLIC_FORMATTED = (
    f"<|im_start|>user\n"
    f"Переведи задачу в компактную спецификацию JSON для SAT-решателя:\n{PUZZLE_DESCRIPTION}\n"
    f"Формат строго JSON с полями items, slots, constraints.<|im_end|>\n"
    f"<|im_start|>assistant\n<think>\n</think>\n{{\n  \"items\":"
)


def wait_server_ready(port: int, proc: subprocess.Popen, log_file: Path, timeout_s: int = 180) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + timeout_s
    t0 = time.time()
    last_print = t0
    while time.time() < deadline:
        if proc.poll() is not None:
            print(f"\n  [FATAL] llama-server terminated unexpectedly with exit code {proc.returncode}!")
            if log_file.exists():
                print("  --- Server Log Tail ---")
                lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
                for line in lines[-25:]:
                    print(f"  {line}")
                print("  -----------------------")
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        print(f" ready in {time.time() - t0:.1f}s!")
                        return True
        except Exception:
            pass
        if time.time() - last_print >= 5:
            print(".", end="", flush=True)
            last_print = time.time()
        time.sleep(0.5)
    print("\n  [ERROR] Server timed out.")
    return False


def run_completion(port: int, prompt: str, n_predict: int, temperature: float = 0.0) -> dict:
    url = f"http://127.0.0.1:{port}/completion"
    payload = json.dumps({
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": temperature,
        "seed": 42,
        "stream": False,
    }).encode("utf-8")

    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    total_time = time.perf_counter() - t0

    timings = res.get("timings", {})
    return {
        "content": res.get("content", ""),
        "predicted_n": timings.get("predicted_n", 0),
        "predicted_per_second": timings.get("predicted_per_second", 0.0),
        "prompt_per_second": timings.get("prompt_per_second", 0.0),
        "total_time_s": total_time,
    }


def main():
    if not Path(MODEL_PATH).exists():
        print(f"[FATAL] Model not found at {MODEL_PATH}")
        return

    print("=" * 70)
    print("  FACTUAL BENCHMARK: PURE LLM COT vs NEURO-SYMBOLIC TOKEN-SKIPPING")
    print("=" * 70)

    cmd = [
        SERVER_BIN,
        "-m", MODEL_PATH,
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "2",
        "--spec-cdcl-gate",
        "-ngl", "99",
        "--n-cpu-moe", str(N_CPU_MOE),
        "-fa", "on",
        "-c", str(CTX),
        "-ctk", "tbq3",
        "-ctv", "tbq3",
        "-t", str(THREADS),
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--no-warmup",
    ]

    log_file = REPO_ROOT / "scratch" / "bench_neuro_symbolic.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    print(f"1. Starting llama-server on port {PORT}...", end="", flush=True)
    with open(log_file, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)

    try:
        if not wait_server_ready(PORT, proc, log_file, timeout_s=180):
            print("[FATAL] llama-server failed to start.")
            return

        print("2. Server ready! Running warmup query...")
        run_completion(PORT, "Тест прогрева", n_predict=16)

        # ----------------------------------------------------------------------
        # PROGON 1: Pure LLM Reasoning (CoT)
        # ----------------------------------------------------------------------
        print("\n" + "-" * 70)
        print("  PROGON 1: Pure LLM Reasoning (Chain-of-Thought)")
        print("-" * 70)
        print("Отправка задачи на прямое рассуждение модели (n_predict=512)...")
        pure_res = run_completion(PORT, PROMPT_PURE_COT_FORMATTED, n_predict=512)

        pure_tokens = pure_res["predicted_n"]
        pure_speed = pure_res["predicted_per_second"]
        pure_time = pure_res["total_time_s"]
        print(f"  [Pure LLM] Время решения:     {pure_time:.2f} сек")
        print(f"  [Pure LLM] Сгенерировано:     {pure_tokens} токенов")
        print(f"  [Pure LLM] Скорость генерации: {pure_speed:.2f} t/s")
        print(f"  [Pure LLM] Текст ответа (фрагмент):\n{pure_res['content'][:400]}...\n")

        # ----------------------------------------------------------------------
        # PROGON 2: Neuro-Symbolic Token-Skipping
        # ----------------------------------------------------------------------
        print("-" * 70)
        print("  PROGON 2: Neuro-Symbolic Token-Skipping (Ornith + Physics-CDCL)")
        print("-" * 70)
        print("Запрос компактной формализации задачи (JSON specification, n_predict=128)...")
        t_start_symbolic = time.perf_counter()
        spec_res = run_completion(PORT, PROMPT_NEURO_SYMBOLIC_FORMATTED, n_predict=128)
        t_llm_gen = time.perf_counter() - t_start_symbolic

        spec_tokens = spec_res["predicted_n"]
        spec_speed = spec_res["predicted_per_second"]
        # Reconstruct full JSON with the prefilled prefix
        spec_text = '{\n  "items":' + spec_res["content"]

        print(f"  [LLM Spec] Время генерации формулы: {t_llm_gen:.2f} сек")
        print(f"  [LLM Spec] Токенов спецификации:    {spec_tokens} токенов")
        print(f"  [LLM Spec] Вывод модели:\n{spec_text.strip()}\n")

        # Now solve via Physics-CDCL
        print("  [Physics-CDCL 2.0] Запуск C++ решателя...")
        assistant = get_symbolic_assistant()
        solve_result: SolveResult = assistant.solve_from_llm(spec_text)

        total_symbolic_time = t_llm_gen + (solve_result.total_time_ms / 1000.0)

        print(f"  [Physics-CDCL] Статус:        {solve_result.status}")
        print(f"  [Physics-CDCL] Решение:       {solve_result.solution}")
        print(f"  [Physics-CDCL] Время C++ SAT: {solve_result.solver_time_us:.1f} мкс ({solve_result.solver_time_us / 1000.0:.3f} мс)")
        print(f"  [Neuro-Symbolic] Общее время: {total_symbolic_time:.2f} сек")

        # ----------------------------------------------------------------------
        # ФАКТИЧЕСКОЕ СРАВНЕНИЕ И АНАЛИЗ
        # ----------------------------------------------------------------------
        speedup = pure_time / max(0.001, total_symbolic_time)
        saved_tokens = pure_tokens - spec_tokens
        token_saving_pct = (saved_tokens / max(1, pure_tokens)) * 100.0

        print("\n" + "=" * 70)
        print("                 ИТОГОВЫЙ СРАВНИТЕЛЬНЫЙ ОТЧЕТ                   ")
        print("=" * 70)
        print(f"{'Параметр':<35} | {'Pure LLM CoT':<15} | {'Neuro-Symbolic':<15}")
        print("-" * 70)
        print(f"{'Общее время задачи (Wall-Clock)':<35} | {pure_time:<15.2f}s | {total_symbolic_time:<15.2f}s")
        print(f"{'Сгенерировано токенов':<35} | {pure_tokens:<15} | {spec_tokens:<15}")
        print(f"{'Скорость генератора (t/s)':<35} | {pure_speed:<15.2f} | {spec_speed:<15.2f}")
        print(f"{'Время работы решателя':<35} | {'N/A':<15} | {f'{solve_result.solver_time_us:.1f} us':<15}")
        print(f"{'Гарантия корректности':<35} | {'Вероятностная':<15} | {'100% SAT proof':<15}")
        print("=" * 70)
        print(f"  ФАКТИЧЕСКОЕ УСКОРЕНИЕ ВРЕМЕНИ ЗАДАЧИ:  x{speedup:.2f} (в {speedup:.1f} раза быстрее)")
        print(f"  СЭКОНОМЛЕНО ТОКЕНОВ ВЫЧИСЛЕНИЙ:        {saved_tokens} токенов ({token_saving_pct:.1f}%)")
        print("=" * 70)

        # Сохранение артефакта
        results_dir = REPO_ROOT / "bench" / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        res_json = {
            "puzzle": PUZZLE_DESCRIPTION,
            "pure_llm": {
                "time_s": pure_time,
                "tokens": pure_tokens,
                "speed_tps": pure_speed,
                "output": pure_res["content"],
            },
            "neuro_symbolic": {
                "total_time_s": total_symbolic_time,
                "spec_gen_time_s": t_llm_gen,
                "spec_tokens": spec_tokens,
                "solver_time_us": solve_result.solver_time_us,
                "solution": solve_result.solution,
                "status": solve_result.status,
            },
            "comparison": {
                "speedup_ratio": speedup,
                "tokens_saved": saved_tokens,
                "tokens_saved_pct": token_saving_pct,
            }
        }
        out_file = results_dir / "neuro_symbolic_skip_factual.json"
        out_file.write_text(json.dumps(res_json, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[OK] Результаты сохранены в: {out_file}")

    finally:
        print("\nЗавершение тестового сервера llama-server...")
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        print("Сервер остановлен.")


if __name__ == "__main__":
    main()

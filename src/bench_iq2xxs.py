#!/usr/bin/env python3
"""Phase 3 benchmark: Q2_K vs IQ2_XXS CPU token-generation speed.

Compares the existing Q2_K turbo model against the new IQ2_XXS turbo model
in CPU-only mode (-ngl 0) to determine if IQ2_XXS is faster on this hardware.

The key metric is tg128 (token generation, 128 tokens) — this is what
matters for decode speed. pp512 (prompt processing) is included for reference.

Usage:
    python src\\bench_iq2xxs.py
    python src\\bench_iq2xxs.py --threads 20 --repetitions 3
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

LLAMA_DIR = Path(r"C:\llama")
TURBO_Q2K  = Path(r"D:\kaskad-turbo\Qwen3.6-27B-turbo-imx.gguf")
TURBO_IQ2  = Path(r"D:\kaskad-turbo\Qwen3.6-27B-turbo-iq2xxs.gguf")
RESULTS    = Path(r"C:\Users\mshat\Desktop\cascade\bench\results")


def run_bench(model: Path, threads: int, reps: int, ngl: int = 0) -> dict:
    """Run llama-bench CPU-only and parse results."""
    exe = LLAMA_DIR / "llama-bench.exe"
    cmd = [
        str(exe),
        "-m", str(model),
        "-ngl", str(ngl),
        "-t", str(threads),
        "-p", "512",
        "-n", "128",
        "-fa", "on",
        "-r", str(reps),
        "-o", "json",
    ]
    print(f"\n  Running: {' '.join(cmd[:6])} ...")
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    elapsed = time.time() - t0

    # llama-bench outputs JSON to stdout (with -o json)
    stdout = proc.stdout.strip()
    stderr = proc.stderr.strip()

    # Parse JSON — llama-bench may print CUDA info to stderr, JSON to stdout
    data = None
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError:
        # Sometimes there's log noise before the JSON
        for line in stdout.splitlines():
            line = line.strip()
            if line.startswith("["):
                try:
                    data = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue
            if line.startswith("{"):
                try:
                    data = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue

    result = {
        "model": model.name,
        "ngl": ngl,
        "threads": threads,
        "reps": reps,
        "elapsed_s": round(elapsed, 1),
        "raw_stdout": stdout[:500] if not data else "",
        "stderr_snippet": stderr[:300] if stderr else "",
    }

    if data and isinstance(data, list):
        # llama-bench JSON format: array of {n_prompt, n_gen, ...}
        for entry in data:
            n_gen = entry.get("n_gen", 0)
            n_prompt = entry.get("n_prompt", 0)
            if n_gen > 0:
                result["tg128_tps"] = entry.get("tg_avg", None)
                result["tg128_stddev"] = entry.get("tg_stddev", None)
            if n_prompt > 0:
                result["pp512_tps"] = entry.get("pp_avg", None)
                result["pp512_stddev"] = entry.get("pp_stddev", None)
    elif data and isinstance(data, dict):
        # Single object format
        if "n_gen" in data:
            result["tg128_tps"] = data.get("tg_avg")
            result["tg128_stddev"] = data.get("tg_stddev")
        if "n_prompt" in data:
            result["pp512_tps"] = data.get("pp_avg")
            result["pp512_stddev"] = data.get("pp_stddev")

    return result


def parse_md_table(stdout: str) -> dict:
    """Fallback: parse markdown table output."""
    result = {}
    for line in stdout.splitlines():
        # Look for lines like: | ... | 512 | 128 | ... | 6.23 ± 0.05 | 3.85 ± 0.02 |
        if "±" in line and "|" in line:
            parts = [p.strip() for p in line.split("|")]
            for i, p in enumerate(parts):
                if "±" in p:
                    val = p.split("±")[0].strip()
                    try:
                        val_f = float(val)
                    except ValueError:
                        continue
                    # Heuristic: first ± is pp, second is tg (or vice versa)
                    if "pp" not in result:
                        result["pp_tps"] = val_f
                    elif "tg" not in result:
                        result["tg_tps"] = val_f
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bench-iq2xxs")
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--repetitions", type=int, default=3)
    ap.add_argument("--q2k-model", default=str(TURBO_Q2K))
    ap.add_argument("--iq2-model", default=str(TURBO_IQ2))
    args = ap.parse_args(argv)

    q2k_path = Path(args.q2k_model)
    iq2_path = Path(args.iq2_model)

    print("=" * 70)
    print("  ФАЗА 3: Замер IQ2_XXS vs Q2_K на CPU")
    print("=" * 70)

    # Check models exist
    if not q2k_path.exists():
        print(f"  ❌ Q2_K модель не найдена: {q2k_path}")
        return 1
    print(f"  ✓ Q2_K turbo: {q2k_path.name} ({q2k_path.stat().st_size / 1e9:.2f} ГБ)")

    if not iq2_path.exists():
        print(f"  ⏳ IQ2_XXS модель ещё не готова: {iq2_path.name}")
        print(f"     Квантование запущено в фоне. Повторите скрипт позже.")
        return 1
    print(f"  ✓ IQ2_XXS turbo: {iq2_path.name} ({iq2_path.stat().st_size / 1e9:.2f} ГБ)")

    size_q2k = q2k_path.stat().st_size / 1e9
    size_iq2 = iq2_path.stat().st_size / 1e9
    print(f"\n  Размер: Q2_K={size_q2k:.2f} ГБ → IQ2_XXS={size_iq2:.2f} ГБ "
          f"({(1 - size_iq2/size_q2k)*100:.1f}% меньше)")

    # Run benchmarks
    print(f"\n  Параметры: -ngl 0 (CPU-only), -t {args.threads}, "
          f"повторов: {args.repetitions}")
    print(f"\n--- Q2_K turbo ---")
    res_q2k = run_bench(q2k_path, args.threads, args.repetitions)

    print(f"\n--- IQ2_XXS turbo ---")
    res_iq2 = run_bench(iq2_path, args.threads, args.repetitions)

    # Results
    print("\n" + "=" * 70)
    print("  РЕЗУЛЬТАТЫ")
    print("=" * 70)

    tg_q2k = res_q2k.get("tg128_tps")
    tg_iq2 = res_iq2.get("tg128_tps")
    pp_q2k = res_q2k.get("pp512_tps")
    pp_iq2 = res_iq2.get("pp512_tps")

    print(f"\n  {'Метрика':<25} {'Q2_K':>12} {'IQ2_XXS':>12} {'Δ':>10}")
    print(f"  {'-'*25} {'-'*12} {'-'*12} {'-'*10}")

    if pp_q2k and pp_iq2:
        delta_pp = (pp_iq2 - pp_q2k) / pp_q2k * 100
        print(f"  {'PP-512 (ток/с)':<25} {pp_q2k:>12.2f} {pp_iq2:>12.2f} {delta_pp:>+9.1f}%")

    if tg_q2k and tg_iq2:
        delta_tg = (tg_iq2 - tg_q2k) / tg_q2k * 100
        print(f"  {'TG-128 (ток/с)':<25} {tg_q2k:>12.2f} {tg_iq2:>12.2f} {delta_tg:>+9.1f}%")
        print()
        if delta_tg > 5:
            verdict = "✅ IQ2_XXS БЫСТРЕЕ — переходить на IQ2_XXS"
        elif delta_tg > 0:
            verdict = "🟡 IQ2_XXS чуть быстрее — выигрыш маргинален"
        elif delta_tg > -5:
            verdict = "🟡 IQ2_XXS примерно равен — нет смысла менять"
        else:
            verdict = "❌ IQ2_XXS МЕДЛЕННЕЕ — оставить Q2_K"
        print(f"  Вердикт: {verdict}")
        print(f"\n  Влияние на cascade (гибрид, ~70% FFN на CPU):")
        if tg_q2k and tg_iq2:
            # Estimate hybrid speed change
            # Current turbo+MTP: 13.3 tok/s with Q2_K FFN
            # If IQ2_XXS is X% faster on CPU TG, hybrid speed changes proportionally
            # to the CPU fraction
            hybrid_delta = delta_tg * 0.65  # ~65% of decode time is CPU FFN
            new_speed = 13.3 * (1 + hybrid_delta / 100)
            print(f"  Прогноз гибридной скорости: 13.3 → ~{new_speed:.1f} ток/с")
    else:
        print("\n  ⚠️ Не удалось распарсить результаты. Сырой вывод:")
        print(f"  Q2_K: {res_q2k}")
        print(f"  IQ2:  {res_iq2}")

    # Save results
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS / "iq2xxs_benchmark.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({"q2k": res_q2k, "iq2xxs": res_iq2}, f, indent=2, ensure_ascii=False)
    print(f"\n  Результаты: {out_file}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
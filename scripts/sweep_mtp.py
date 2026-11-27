#!/usr/bin/env python3
"""sweep_mtp.py — раскладывает РЕАЛЬНЫЙ пасс чемпиона по фазам.

ЗАЧЕМ. Модель пасса (calib.json + планшет) предсказывала ~124 мс на пасс.
Замер дал 133 мс без спекуляции (модель верна) и 366 мс с MTP при n_max=3.
Разрыв целиком в верификации нескольких позиций: байты те же, но CPU-ярус
переиспользует веса для n позиций и упирается в ВЫЧИСЛЕНИЯ, а не в полосу.

Этот скрипт меряет кривую «n_max -> ток/с» и раскладывает каждый пасс на:
  - positions      = 1 + n_max               (позиций в батче верификации)
  - ms/pass        = predicted_ms / passes
  - tokens/pass    = predicted_n / passes
  - GMAC/pass      = positions * weights_cpu     (работа CPU-яруса)
  - MAC/s          = GMAC/pass / (ms/pass)       (реальная скорость яруса)
  - compute-bound? = MAC/s > bandwidth-эквивалент

Если MAC/s выходит заметно ниже замера микроядер — значит ярус деградирует
с ростом батча, и оптимум n_max ниже, чем подсказывает один acceptance rate.

Требует свободной машины. Каждый конфиг = загрузка модели ~40 с + генерация.
  python scripts/sweep_mtp.py            # n_max 1,2,4 + baseline без спекуляции
  python scripts/sweep_mtp.py --stats    # пересчитать по готовому JSON
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "bench" / "results" / "sweep_mtp.json"

LLAMA = Path(r"C:\llama\llama-server.exe")
MODEL = Path(r"D:\kaskad-turbo\Qwen3.8-27B-Q3_K_S-turbo-q2_k.gguf")
PORT = 8091
HOST = "127.0.0.1"

# CPU-резидентные веса (турбо Q2_K): блоки 0..49, три FFN-матрицы
FFN_BLOCK_BYTES = 38_297_600 * 3 / 6.0   # см. примечание в отчёте; уточняется замером
WEIGHTS_CPU_GB = 4.25                    # замерено: FILE_RAM_CPU_FFN_MIB = 4328
BYTES_PER_WEIGHT_Q2K = 0.32

PROMPT = (
    "def quicksort(arr):\n"
    "    if len(arr) <= 1:\n"
    "        return arr\n"
    "    pivot = arr[len(arr) // 2]\n"
    "    left = [x for x in arr if x < pivot]\n"
    "    mid = [x for x in arr if x == pivot]\n"
    "    right = [x for x in arr if x > pivot]\n"
    "    return "
)


def base_args(n_max: int | None) -> list[str]:
    args = [
        str(LLAMA), "-m", str(MODEL),
        "-ngl", "99",
        "-ot", r"blk\.([0-9]|[1-4][0-9])\.ffn_(up|gate|down)=CPU",
        "-fa", "on", "-c", "8192", "-ctk", "q8_0", "-ctv", "q8_0",
        "-t", "20", "-np", "1",
        "--host", HOST, "--port", str(PORT), "-lv", "2",
    ]
    if n_max is None:
        args += ["--spec-type", "none"]
    else:
        args += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(n_max),
                 "-ctxcp", "2"]
    return args


def wait_ready(proc: subprocess.Popen, timeout: float = 420.0) -> bool:
    url = f"http://{HOST}:{PORT}/health"
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2.0)
    return False


def completion(n_predict: int = 256) -> dict:
    body = json.dumps({
        "prompt": PROMPT, "n_predict": n_predict,
        "temperature": 0, "top_k": 1, "cache_prompt": False,
    }).encode()
    req = urllib.request.Request(
        f"http://{HOST}:{PORT}/completion", data=body,
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read().decode())


def kill_tree(proc: subprocess.Popen) -> None:
    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                   capture_output=True)


def run_one(n_max: int | None, log_path: Path) -> dict | None:
    label = "no-spec" if n_max is None else f"mtp n_max={n_max}"
    print(f"\n--- {label} ---", flush=True)
    args = base_args(n_max)
    with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
        proc = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT)
    try:
        if not wait_ready(proc):
            print(f"  НЕ ПОДНЯЛСЯ, см. {log_path}", flush=True)
            return None
        print("  поднялся, генерирую...", flush=True)
        res = completion()
        t = res.get("timings", {})
        return {"label": label, "n_max": n_max, "timings": t}
    finally:
        kill_tree(proc)
        time.sleep(3.0)


def analyze(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        t = r.get("timings") or {}
        n_pred = t.get("predicted_n") or 0
        ms = t.get("predicted_ms") or 0.0
        if not n_pred or not ms:
            continue
        draft_n = t.get("draft_n") or 0
        accepted = t.get("draft_n_accepted") or 0
        passes = n_pred - accepted if draft_n else n_pred
        positions = 1 + (r["n_max"] or 0)
        ms_pass = ms / passes if passes else 0.0
        tok_pass = n_pred / passes if passes else 0.0
        tps = n_pred / (ms / 1000.0)
        gmac_pass = positions * (WEIGHTS_CPU_GB / BYTES_PER_WEIGHT_Q2K)
        mac_s = gmac_pass / (ms_pass / 1000.0) / 1e9 if ms_pass else 0.0
        bw_equiv_ms = WEIGHTS_CPU_GB / 45.31 * 1000.0   # время, если бы ярус был полосовым
        compute_ms = positions * (WEIGHTS_CPU_GB / BYTES_PER_WEIGHT_Q2K) / mac_s * 1000.0 if mac_s else 0.0
        out.append({
            "label": r["label"], "n_max": r["n_max"],
            "predicted_n": n_pred, "predicted_ms": round(ms, 1),
            "passes": passes, "positions": positions,
            "ms_per_pass": round(ms_pass, 1),
            "tokens_per_pass": round(tok_pass, 3),
            "tps": round(tps, 2),
            "draft_acceptance": round(accepted / draft_n, 3) if draft_n else None,
            "gmac_per_pass": round(gmac_pass, 1),
            "cpu_mac_per_s": round(mac_s, 0),
            "cpu_bw_only_ms": round(bw_equiv_ms, 1),
        })
    return out


def print_table(rows: list[dict]) -> None:
    print("\n" + "=" * 104)
    print("РЕАЛЬНЫЙ ПАСС ЧЕМПИОНА")
    print("=" * 104)
    print(f"{'конфиг':<14} {'поз':>4} {'ток/пасс':>9} {'мс/пасс':>9} {'ток/с':>7} "
          f"{'accept':>7} {'GMAC/пасс':>10} {'MAC/с':>8}")
    print("-" * 104)
    for r in rows:
        acc = f"{r['draft_acceptance']:.3f}" if r["draft_acceptance"] else "—"
        print(f"{r['label']:<14} {r['positions']:>4} {r['tokens_per_pass']:>9.2f} "
              f"{r['ms_per_pass']:>9.1f} {r['tps']:>7.2f} {acc:>7} "
              f"{r['gmac_per_pass']:>10.1f} {r['cpu_mac_per_s']:>8.0f}")
    print("-" * 104)
    base = next((r for r in rows if r["n_max"] is None), None)
    if base:
        print(f"полосовой пол пасса (1 позиция): {base['ms_per_pass']:.1f} мс "
              f"(модель: {base['cpu_bw_only_ms']:.1f} мс CPU + ~30 мс GPU)")
    best = max(rows, key=lambda r: r["tps"])
    print(f"ЛУЧШИЙ: {best['label']} -> {best['tps']:.2f} ток/с")
    print("=" * 104)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nmax", default="1,2,4")
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()

    OUT.parent.mkdir(parents=True, exist_ok=True)

    if args.stats:
        data = json.loads(OUT.read_text(encoding="utf-8"))
        print_table(data["analysis"])
        return 0

    if not LLAMA.exists():
        raise SystemExit(f"нет {LLAMA}")
    if not MODEL.exists():
        raise SystemExit(f"нет {MODEL}")

    raw: list[dict] = []
    if not args.no_baseline:
        r = run_one(None, ROOT / "scratch" / "sweep_nospec.log")
        if r:
            raw.append(r)
    for nm in [int(x) for x in args.nmax.split(",") if x.strip()]:
        r = run_one(nm, ROOT / "scratch" / f"sweep_mtp{nm}.log")
        if r:
            raw.append(r)

    analysis = analyze(raw)
    payload = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "model": str(MODEL), "weights_cpu_gb": WEIGHTS_CPU_GB,
               "raw": raw, "analysis": analysis}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print_table(analysis)
    print(f"\nсохранено: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

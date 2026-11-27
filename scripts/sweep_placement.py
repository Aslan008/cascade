#!/usr/bin/env python3
"""sweep_placement.py — сдвигается ли оптимум раскладки в compute-связанном режиме?

ГИПОТЕЗА. Планировщик «Каскада» выбирал, сколько FFN-блоков держать на CPU,
под ПОЛОСОВУЮ модель пасса: минимизировать sum(bytes/BW). Это верно при batch=1.
Но замер (sweep_mtp) показал: пасс с MTP — это батч из 3 позиций, где CPU-ярус
упирается в ВЫЧИСЛЕНИЯ (~170 мс из 294), а не в полосу (~94 мс). В таком режиме
выгодно убрать вычисления с CPU даже ценой того, что GPU прочитает больше байт:
у GPU 94% вычислительного простоя, у CPU его нет.

Тест: фиксируем n_max=2, двигаем границу CPU-блоков вниз (49 -> 43 -> 37 -> 31)
и смотрим ток/с. Если ток/с растёт — оптимум раскладки действительно сдвинут,
и планировщик недооптимизирован для спекулятивного режима.

Одновременно снимается VRAM после загрузки: видно, сколько места осталось,
то есть насколько границу вообще можно двигать.

  python scripts/sweep_placement.py
  python scripts/sweep_placement.py --blocks 49,45,41,37
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "bench" / "results" / "sweep_placement.json"

LLAMA = Path(r"C:\llama\llama-server.exe")
MODEL = Path(r"D:\kaskad-turbo\Qwen3.8-27B-Q3_K_S-turbo-q2_k.gguf")
PORT = 8092
HOST = "127.0.0.1"
N_MAX = 2          # переопределяется --nmax
N_THREADS = 20     # переопределяется --threads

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


def ot_regex(n_cpu_blocks: int) -> str:
    """Регекс ggml: ffn_{up,gate,down} блоков 0..n_cpu_blocks -> CPU, остальные на GPU."""
    if n_cpu_blocks >= 63:
        idx = r"[0-9]|[1-5][0-9]|6[0-3]"
    else:
        hi = n_cpu_blocks
        alts = [r"[0-9]"]
        if hi >= 10:
            lo_tens = 1
            hi_tens = hi // 10
            for tens in range(lo_tens, hi_tens + 1):
                lo = tens * 10
                hh = min(hi, lo + 9)
                if lo == hh:
                    alts.append(str(lo))
                else:
                    alts.append(f"{tens}[0-{hh - lo}]")
        idx = "|".join(alts)
    return rf"blk\.({idx})\.ffn_(up|gate|down)=CPU"


def vram_used_mib() -> int | None:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        return int(r.stdout.strip().splitlines()[0])
    except Exception:
        return None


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


def run_one(n_cpu_blocks: int) -> dict | None:
    print(f"\n--- CPU-блоков 0..{n_cpu_blocks} ---", flush=True)
    args = [
        str(LLAMA), "-m", str(MODEL), "-ngl", "99",
        "-ot", ot_regex(n_cpu_blocks),
        "-fa", "on", "-c", "8192", "-ctk", "q8_0", "-ctv", "q8_0",
        "-t", str(N_THREADS), "-np", "1", "-ctxcp", "2",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", str(N_MAX),
        "--host", HOST, "--port", str(PORT), "-lv", "2",
    ]
    log = ROOT / "scratch" / f"placement_{n_cpu_blocks}.log"
    with open(log, "w", encoding="utf-8", errors="replace") as lf:
        proc = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT)
    try:
        if not wait_ready(proc):
            print(f"  НЕ ПОДНЯЛСЯ (вероятно VRAM), см. {log}", flush=True)
            return {"n_cpu_blocks": n_cpu_blocks, "error": "load_failed",
                    "vram_mib": vram_used_mib()}
        vram = vram_used_mib()
        print(f"  поднялся, VRAM={vram} MiB, генерирую...", flush=True)
        res = completion()
        return {"n_cpu_blocks": n_cpu_blocks, "vram_mib": vram,
                "timings": res.get("timings", {})}
    finally:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        time.sleep(3.0)


def analyze(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        if r.get("error"):
            out.append({"n_cpu_blocks": r["n_cpu_blocks"], "error": r["error"],
                        "vram_mib": r.get("vram_mib")})
            continue
        t = r.get("timings", {})
        n_pred = t.get("predicted_n") or 0
        ms = t.get("predicted_ms") or 0.0
        if not n_pred or not ms:
            continue
        acc = t.get("draft_n_accepted") or 0
        passes = n_pred - acc if t.get("draft_n") else n_pred
        out.append({
            "n_cpu_blocks": r["n_cpu_blocks"],
            "gpu_ffn_blocks": 63 - r["n_cpu_blocks"],
            "vram_mib": r.get("vram_mib"),
            "tps": round(n_pred / (ms / 1000.0), 2),
            "ms_per_pass": round(ms / passes, 1) if passes else None,
            "tokens_per_pass": round(n_pred / passes, 3) if passes else None,
            "acceptance": round(acc / t["draft_n"], 3) if t.get("draft_n") else None,
        })
    return out


def print_table(rows: list[dict]) -> None:
    ok = [r for r in rows if "tps" in r]
    print("\n" + "=" * 88)
    print(f"РАСКЛАДКА vs СКОРОСТЬ (n_max={N_MAX}, greedy, один и тот же промпт)")
    print("=" * 88)
    print(f"{'CPU блоков':>11} {'GPU FFN':>8} {'VRAM MiB':>9} {'ток/с':>7} "
          f"{'мс/пасс':>9} {'ток/пасс':>9} {'accept':>7}")
    print("-" * 88)
    for r in rows:
        if "tps" not in r:
            print(f"{r['n_cpu_blocks']:>11} {'—':>8} {str(r.get('vram_mib') or '—'):>9} "
                  f"  ОШИБКА: {r.get('error')}")
            continue
        print(f"{r['n_cpu_blocks']:>11} {r['gpu_ffn_blocks']:>8} "
              f"{str(r['vram_mib'] or '—'):>9} {r['tps']:>7.2f} "
              f"{r['ms_per_pass']:>9.1f} {r['tokens_per_pass']:>9.2f} "
              f"{r['acceptance'] if r['acceptance'] else 0:>7.3f}")
    print("-" * 88)
    if ok:
        base = next((r for r in ok if r["n_cpu_blocks"] == 49), ok[0])
        best = max(ok, key=lambda r: r["tps"])
        print(f"базовая раскладка (0..49): {base['tps']:.2f} ток/с")
        print(f"ЛУЧШАЯ: CPU 0..{best['n_cpu_blocks']} -> {best['tps']:.2f} ток/с "
              f"({(best['tps'] / base['tps'] - 1) * 100:+.1f}%)")
    print("=" * 88)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blocks", default="49,43,37,31")
    ap.add_argument("--nmax", type=int, default=2)
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--tag", default="")
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()
    global N_MAX, N_THREADS
    N_MAX = args.nmax
    N_THREADS = args.threads
    out_path = OUT if not args.tag else OUT.with_name(f"sweep_placement_{args.tag}.json")
    OUT.parent.mkdir(parents=True, exist_ok=True)

    if args.stats:
        print_table(json.loads(out_path.read_text(encoding="utf-8"))["analysis"])
        return 0

    raw = []
    for n in [int(x) for x in args.blocks.split(",") if x.strip()]:
        r = run_one(n)
        if r:
            raw.append(r)

    analysis = analyze(raw)
    out_path.write_text(json.dumps({"generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
                               "n_max": N_MAX, "raw": raw, "analysis": analysis},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print_table(analysis)
    print(f"\nсохранено: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""optimize_placement.py — ищет оптимум раскладки ПО ЗАМЕРУ, а не по модели байт.

ПОЧЕМУ. `kaskad-plan` выбирает границу CPU/GPU, минимизируя Σ(bytes/BW). Это верно
для batch=1, но пасс с MTP — батч из 3 позиций, где каждая позиция стоит 45–80 мс
при неизменных байтах (см. reports/PLACEMENT_COMPUTE_BOUND.md). Внутри неверной
целевой функции оптимум ищется правильно — просто не тот. Замер дал +36%.

Этот скрипт не доверяет никакой модели: он запускает сервер и измеряет ток/с,
потому что кривая унимодальна и её дешевле пройти ногами, чем угадать формулу.
Границы (сколько блоков, сколько потоков, какая глубина) у каждого кванта свои —
поэтому результат всегда пишется с параметрами, при которых получен.

СТРАТЕГИЯ (унимодальная кривая, шум ~1%):
  1. грубая сетка по границе блоков при лучшем числе потоков;
  2. уточнение ±шаг вокруг лучшей точки;
  3. повтор лучшей точки дважды — если разброс > 2%, точка считается шумной
     и берётся следующая по стабильности.
Кэш: измеренные (blocks, threads, nmax) не перемеряются между запусками.

  python scripts/optimize_placement.py                        # текущая модель
  python scripts/optimize_placement.py --model D:\\x.gguf --nmax 2
  python scripts/optimize_placement.py --report               # только таблица по кэшу
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "bench" / "results" / "placement_cache.json"
OUT = ROOT / "bench" / "results" / "placement_optimized.json"

LLAMA = Path(r"C:\llama\llama-server.exe")
DEFAULT_MODEL = Path(r"D:\kaskad-turbo\Qwen3.8-27B-Q3_K_S-turbo-q2_k.gguf")
PORT = 8093
HOST = "127.0.0.1"
MAX_BLOCK = 63          # блоков всего у Qwen3.8-27B
VRAM_TOTAL_MIB = 8188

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
    """ggml-регекс: FFN блоков 0..n -> CPU, остальные на GPU."""
    alts = [r"[0-9]"]
    hi = n_cpu_blocks
    if hi >= 10:
        for tens in range(1, hi // 10 + 1):
            lo = tens * 10
            hh = min(hi, lo + 9)
            alts.append(str(lo) if lo == hh else f"{tens}[0-{hh - lo}]")
    if hi % 10 == 9 and hi >= 10:
        pass
    return rf"blk\.({'|'.join(alts)})\.ffn_(up|gate|down)=CPU"


def vram_mib() -> int | None:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        return int(r.stdout.strip().splitlines()[0])
    except Exception:
        return None


def wait_ready(proc: subprocess.Popen, timeout: float = 420.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://{HOST}:{PORT}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2.0)
    return False


def completion(n_predict: int = 256) -> dict:
    body = json.dumps({"prompt": PROMPT, "n_predict": n_predict,
                       "temperature": 0, "top_k": 1,
                       "cache_prompt": False}).encode()
    req = urllib.request.Request(
        f"http://{HOST}:{PORT}/completion", data=body,
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read().decode())


def load_cache() -> dict:
    if CACHE.exists():
        return json.loads(CACHE.read_text(encoding="utf-8"))
    return {}


def save_cache(c: dict) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(c, ensure_ascii=False, indent=2), encoding="utf-8")


def key(blocks: int, threads: int, nmax: int, model: Path) -> str:
    return f"{model.name}|b{blocks}|t{threads}|n{nmax}"


def measure(blocks: int, threads: int, nmax: int, model: Path,
            cache: dict, force: bool = False) -> dict:
    k = key(blocks, threads, nmax, model)
    if not force and k in cache and "tps" in cache[k]:
        print(f"  [cache] b{blocks} t{threads} n{nmax} -> {cache[k]['tps']} ток/с", flush=True)
        return cache[k]

    print(f"  [meas] b{blocks} t{threads} n{nmax} ...", flush=True)
    args = [
        str(LLAMA), "-m", str(model), "-ngl", "99", "-ot", ot_regex(blocks),
        "-fa", "on", "-c", "8192", "-ctk", "q8_0", "-ctv", "q8_0",
        "-t", str(threads), "-np", "1", "-ctxcp", "2",
        "--spec-type", "draft-mtp", "--spec-draft-n-max", str(nmax),
        "--host", HOST, "--port", str(PORT), "-lv", "2",
    ]
    log = ROOT / "scratch" / f"opt_b{blocks}_t{threads}_n{nmax}.log"
    with open(log, "w", encoding="utf-8", errors="replace") as lf:
        proc = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT)
    try:
        if not wait_ready(proc):
            rec = {"blocks": blocks, "threads": threads, "nmax": nmax,
                   "error": "load_failed", "vram_mib": vram_mib()}
            cache[k] = rec
            save_cache(cache)
            print("    НЕ ПОДНЯЛСЯ (VRAM?), точка отброшена", flush=True)
            return rec
        vram = vram_mib()
        res = completion()
        t = res.get("timings", {})
        n_pred = t.get("predicted_n") or 0
        ms = t.get("predicted_ms") or 0.0
        acc = t.get("draft_n_accepted") or 0
        passes = n_pred - acc if t.get("draft_n") else n_pred
        rec = {
            "blocks": blocks, "threads": threads, "nmax": nmax,
            "vram_mib": vram,
            "tps": round(n_pred / (ms / 1000.0), 2) if ms else None,
            "ms_per_pass": round(ms / passes, 1) if passes else None,
            "tokens_per_pass": round(n_pred / passes, 3) if passes else None,
            "acceptance": round(acc / t["draft_n"], 3) if t.get("draft_n") else None,
        }
        cache[k] = rec
        save_cache(cache)
        print(f"    -> {rec['tps']} ток/с, VRAM={vram} MiB", flush=True)
        return rec
    finally:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        time.sleep(2.5)


def ok(rec: dict | None) -> bool:
    return bool(rec and rec.get("tps"))


def best_of(recs: list[dict]) -> dict | None:
    good = [r for r in recs if ok(r)]
    return max(good, key=lambda r: r["tps"]) if good else None


def search(model: Path, nmax: int, cache: dict,
           thread_candidates=(12, 16, 20),
           coarse=(25, 28, 31, 34, 37, 40, 43)) -> dict:
    print("\n[1/4] потоки при границе 40", flush=True)
    t_recs = [measure(40, th, nmax, model, cache) for th in thread_candidates]
    bt = best_of(t_recs)
    if not bt:
        raise SystemExit("ни один конфиг не поднялся на шаге 1 — проверь VRAM")
    threads = bt["threads"]
    print(f"  лучшие потоки: {threads}", flush=True)

    print(f"\n[2/4] грубая сетка границы при t{threads}", flush=True)
    b_recs = [measure(b, threads, nmax, model, cache) for b in coarse]
    bb = best_of(b_recs)
    if not bb:
        raise SystemExit("ни один конфиг не поднялся на шаге 2")
    print(f"  лучшая граница: {bb['blocks']} ({bb['tps']} ток/с)", flush=True)

    print(f"\n[3/4] уточнение вокруг {bb['blocks']} и проверка шума", flush=True)
    refine = sorted({max(5, bb["blocks"] - 2), bb["blocks"] + 2})
    r_recs = [measure(b, threads, nmax, model, cache) for b in refine]

    best = best_of([bb] + r_recs)

    # [4/4] Перепроверка потоков НА НАЙДЕННОЙ ГРАНИЦЕ.
    # Оптимум по потокам зависит от границы (E-ядра помогают только когда ярус
    # полосовой, и вредят когда compute-связан), поэтому фиксировать его заранее
    # на произвольной границе нельзя — это даёт ошибку в единицы процентов.
    print(f"\n[4/4] перепроверка потоков на границе {best['blocks']}", flush=True)
    t2 = [measure(best["blocks"], th, nmax, model, cache) for th in thread_candidates]
    top2 = best_of(t2)
    if top2 and ok(top2) and top2["tps"] > best["tps"]:
        best = top2
    threads = best["threads"]

    # два форсированных повтора ИТОГОВОЙ точки — только они дают честный разброс
    reps = [measure(best["blocks"], threads, nmax, model, cache, force=True) for _ in range(2)]
    tps = [best["tps"]] + [r["tps"] for r in reps if ok(r)]
    spread = (max(tps) - min(tps)) / statistics.mean(tps) if len(tps) > 1 else 0.0
    print(f"  разброс итоговой точки: {spread * 100:.1f}%", flush=True)

    stable = spread <= 0.02
    if not stable:
        print("  ВНИМАНИЕ: точка шумная, беру следующую по стабильности", flush=True)
        ranked = sorted([r for r in ([bb] + r_recs + t2) if ok(r)],
                        key=lambda r: -r["tps"])
        best = ranked[0]

    return {
        "best": best,
        "threads": threads,
        "nmax": nmax,
        "tps_mean": round(statistics.mean(tps), 2),
        "tps_spread_pct": round(spread * 100, 1),
        "stable": stable,
        "all": [r for r in (t_recs + b_recs + r_recs + t2 + reps) if r],
    }


def print_result(res: dict, model: Path, baseline: float | None) -> None:
    b = res["best"]
    print("\n" + "=" * 78)
    print("ОПТИМУМ РАСКЛАДКИ (по замеру, не по модели)")
    print("=" * 78)
    print(f"модель:      {model.name}")
    print(f"CPU FFN:     0..{b['blocks']}   (GPU FFN: {MAX_BLOCK - b['blocks']} блоков)")
    print(f"потоки:      {res['threads']}")
    print(f"n_max:       {res['nmax']}")
    print(f"VRAM:        {b['vram_mib']} / {VRAM_TOTAL_MIB} МиБ")
    print(f"скорость:    {res['tps_mean']:.2f} ток/с (разброс {res['tps_spread_pct']}%)")
    if baseline:
        print(f"к базовой:   {(res['tps_mean'] / baseline - 1) * 100:+.1f}% "
              f"(база {baseline:.2f} ток/с)")
    print("-" * 78)
    print("КОМАНДА:")
    print(f'  -ot "{ot_regex(b["blocks"])}" -t {res["threads"]} '
          f'--spec-type draft-mtp --spec-draft-n-max {res["nmax"]}')
    print("=" * 78)


def print_history(cache: dict) -> None:
    rows = [v for v in cache.values() if ok(v)]
    print(f"{'blocks':>7} {'thr':>4} {'nmax':>5} {'ток/с':>7} {'мс/пасс':>9} {'VRAM':>6}")
    print("-" * 46)
    for r in sorted(rows, key=lambda r: (r["nmax"], r["threads"], r["blocks"])):
        print(f"{r['blocks']:>7} {r['threads']:>4} {r['nmax']:>5} {r['tps']:>7.2f} "
              f"{str(r.get('ms_per_pass') or '—'):>9} {str(r.get('vram_mib') or '—'):>6}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--nmax", type=int, default=2)
    ap.add_argument("--baseline", type=float, default=9.82,
                    help="ток/с конфига как есть, для отчёта")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--reset", action="store_true", help="забыть кэш")
    args = ap.parse_args()

    model = Path(args.model)
    cache = {} if args.reset else load_cache()

    if args.report:
        print_history(cache)
        return 0

    if not LLAMA.exists():
        raise SystemExit(f"нет {LLAMA}")
    if not model.exists():
        raise SystemExit(f"нет {model}")

    res = search(model, args.nmax, cache)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": str(model), "result": res,
        "command": {
            "ot": ot_regex(res["best"]["blocks"]),
            "threads": res["threads"],
            "nmax": res["nmax"],
            "spec_type": "draft-mtp",
        },
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print_result(res, model, args.baseline)
    print(f"\nсохранено: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

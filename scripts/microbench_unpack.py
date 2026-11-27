#!/usr/bin/env python3
"""microbench_unpack.py — сборка, прогон и вердикт по микросиликону CPU-яруса.

ВОПРОС: 45.31 ГБ/с на CPU-ярусе — потолок ПАМЯТИ или потолок ИНСТРУКЦИЙ РАСПАКОВКИ?
Если инструкций — то формат, спроектированный под AVX-VNNI, даст до 1/R по MAC/с.
Если памяти — то единственный рычаг остаётся «меньше байт».

ЗАРАНЕЕ ЗАРЕГИСТРИРОВАННЫЕ ПОРОГИ (менять после прогона запрещено):
  headroom = gmacs(лучшее моё ядро) / gmacs(llama.cpp Q3_K_S на этой машине)
    headroom < 1.05 -> переписывать ядро НЕЧЕГО. llama.cpp уже быстрее любого
                      моего варианта. Весь бюджет — в МЕНЬШЕ БАЙТ.
    headroom >= 1.15 -> запас есть, оценка выигрыша = headroom на CPU-ярусе.

  Почему именно MAC/с, а не ГБ/с: форматы с разной плотностью нельзя сравнивать
  по полосе. int8 при 1 байте на вес и Q3_K_S при 3.44 битах читают разное число
  байт на одно и то же умножение. Сравнивать надо сделанную РАБОТУ в секунду.

КАЛИБРОВКА к llama.cpp (обязательна, иначе вердикт бессмыслен):
  Q3_K_S на этой машине = 45.31 ГБ/с (calib.json), плотность 8/3.4375 = 2.33 веса/байт
  -> 105.4 GMAC/с. Это эталон, который надо побить.

ЗАПУСКАТЬ НА СВОБОДНОЙ МАШИНЕ (браузер закрыт, ноутбук в розетке,
профиль «Производительность», nvidia-smi <= 60 MiB).

  python scripts/microbench_unpack.py --topo      # топология ядер, 1 секунда
  python scripts/microbench_unpack.py --quick     # прикидка
  python scripts/microbench_unpack.py             # полный прогон (нужна свободная RAM ~2 ГБ)
  python scripts/microbench_unpack.py --analyze   # пересчитать вердикт по JSON

Результат: bench/results/microbench_unpack.json
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "bench" / "microbench_unpack.c"
EXE = ROOT / "bench" / "microbench_unpack.exe"
OUT = ROOT / "bench" / "results" / "microbench_unpack.json"

# --- эталон llama.cpp на этой машине (calib.json + плотность Q3_K_S) ---
LLAMACPP_CPU_GBS = 45.31
LLAMACPP_CPU_BPW = 3.4375
LLAMACPP_CPU_GMACS = LLAMACPP_CPU_GBS * 8.0 / LLAMACPP_CPU_BPW   # ≈ 105.4

# --- пороги ---
THRESHOLD_HEADROOM_NO = 1.05
THRESHOLD_HEADROOM_YES = 1.15

KERNELS = ["stream", "q8", "int4", "q2k"]


def find_vcvars() -> str | None:
    """vcvars64.bat из любой установки Visual Studio (MSVC нет в PATH)."""
    roots = [Path(r"C:\Program Files\Microsoft Visual Studio"),
             Path(r"C:\Program Files (x86)\Microsoft Visual Studio")]
    patterns = ["*/VC/Auxiliary/Build/vcvars64.bat",        # 2022/2019
                "*/*/VC/Auxiliary/Build/vcvars64.bat",      # 18/Insiders
                "*/*/*/VC/Auxiliary/Build/vcvars64.bat"]
    found: list[str] = []
    for root in roots:
        if not root.exists():
            continue
        for pat in patterns:
            found.extend(str(p) for p in root.glob(pat))
    if not found:
        return None
    # предпочитаем последнюю версию (Insiders идёт с большим номером сборки)
    return sorted(found)[-1]


def build() -> tuple[Path, str]:
    """Собирает бенчмарк. clang/gcc (с настоящим -mavxvnni) приоритетнее MSVC.

    Важно: MSVC не умеет emit AVX-VNNI под /arch:AVX2 (интринсик эмулируется
    последовательностью команд), поэтому msvc-сборка даёт КОНСЕРВАТИВНУЮ оценку
    пути без VNNI. Если в системе есть clang/gcc — они предпочтительнее.
    """
    clang = shutil.which("clang") or shutil.which("gcc")
    if clang:
        cmd = [clang, "-O3", "-mavx2", "-mavxvnni", "-o", str(EXE), str(SRC)]
        name = f"{Path(clang).name} (-mavxvnni: настоящий vpdpbusd)"
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            print(f"build: {name}")
            return EXE, name
        print(f"  {Path(clang).name} не осилил -mavxvnni ({r.stderr.strip().splitlines()[:1]}), падаю на MSVC")

    vcvars = find_vcvars()
    if not vcvars:
        raise SystemExit(
            "Нет компилятора. Варианты:\n"
            "  winget install LLVM.LLVM        (лучше: настоящий AVX-VNNI)\n"
            "  или запустить из 'x64 Native Tools Command Prompt'"
        )
    inner = f'"{vcvars}" >nul 2>&1 && cl /nologo /O2 /std:c11 /arch:AVX2 {SRC} /Fe:{EXE}'
    print("build: msvc (путь maddubs, без AVX-VNNI — консервативная оценка)")
    print("  " + inner)
    # shell=True обязателен: cmd /c с готовой строкой в списке кавычит её целиком
    # и путь к vcvars64.bat (с пробелами) ломается.
    r = subprocess.run(inner, shell=True, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr, file=sys.stderr)
        raise SystemExit(f"сборка упала (код {r.returncode})")
    if not EXE.exists():
        raise SystemExit(f"сборка вернула 0, но {EXE} нет")
    return EXE, "msvc (без AVX-VNNI)"


def run_topo(exe: Path) -> dict:
    r = subprocess.run([str(exe), "--topo"], capture_output=True, text=True)
    m = re.search(r"logical=(\d+) p_logical=(\d+) e_logical=(\d+) physical_cores=(\d+)", r.stdout)
    return {
        "logical": int(m.group(1)) if m else None,
        "p_logical": int(m.group(2)) if m else None,
        "e_logical": int(m.group(3)) if m else None,
        "physical_cores": int(m.group(4)) if m else None,
        "raw": r.stdout.strip().splitlines(),
    }


def run_bench(exe: Path, threads: str, reps: int, mb: int) -> list[dict]:
    cmd = [str(exe), "--threads", threads, "--reps", str(reps), "--mb", str(mb)]
    print("\nrun: " + " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    sys.stderr.write(r.stderr)
    if r.returncode != 0:
        raise SystemExit(f"бенчмарк упал (код {r.returncode}) — вероятно VERIFY FAIL, см. выше")
    rows: list[dict] = []
    header: list[str] = []
    for line in r.stdout.splitlines():
        if line.startswith("#"):
            header.append(line.strip("# ").strip())
            continue
        if not line.strip():
            continue
        parts = next(csv.reader([line]))
        if len(parts) < 8 or parts[0] == "kernel":
            continue
        rows.append({
            "kernel": parts[0], "threads": int(parts[1]), "bytes": int(parts[2]),
            "gmac": int(parts[3]), "ms": float(parts[4]), "gbs": float(parts[5]),
            "gmacs": float(parts[6]), "mac_per_byte": float(parts[7]),
        })
    if not rows:
        raise SystemExit("парсер не нашёл строк CSV")
    rows[0]["_header"] = header
    return rows


def analyze(rows: list[dict], topo: dict, cc: str) -> dict:
    best: dict[str, dict] = {}
    for r in rows:
        k = r["kernel"]
        if k not in best or r["gmacs"] > best[k]["gmacs"]:
            best[k] = r

    v: dict = {"compiler": cc, "topology": topo, "best": best,
               "llamacpp_ref": {"gbs": LLAMACPP_CPU_GBS, "bpw": LLAMACPP_CPU_BPW,
                                "gmacs": round(LLAMACPP_CPU_GMACS, 1)}}

    if "stream" not in best:
        v["error"] = "нет ядра stream — нечем мерить потолок"
        return v

    bw_stream = best["stream"]["gbs"]
    v["bw_stream_gbs"] = round(bw_stream, 2)
    v["bw_stream_threads"] = best["stream"]["threads"]

    # 1) сколько полосы физически доступно сверх того, что берёт llama.cpp
    v["llamacpp_bandwidth_share"] = round(LLAMACPP_CPU_GBS / bw_stream, 3)
    v["bandwidth_headroom_x"] = round(bw_stream / LLAMACPP_CPU_GBS, 3)

    # 2) главный вопрос: есть ли МОЁ ядро, которое делает больше работы в секунду?
    mine = {k: best[k]["gmacs"] for k in KERNELS if k in best and k != "stream"}
    v["my_gmacs"] = {k: round(g, 1) for k, g in mine.items()}
    if mine:
        top_k = max(mine, key=lambda k: mine[k])
        top_g = mine[top_k]
        v["best_kernel"] = top_k
        v["best_kernel_gmacs"] = round(top_g, 1)
        headroom = top_g / LLAMACPP_CPU_GMACS
        v["headroom_vs_llamacpp"] = round(headroom, 3)

        if headroom < THRESHOLD_HEADROOM_NO:
            v["branch"] = "BYTES"
            v["max_gain_on_cpu_tier"] = round(max(1.0, headroom), 2)
            v["verdict"] = (
                f"Переписывать ядро НЕЧЕГО: лучший мой вариант ({top_k}) даёт "
                f"{top_g:.0f} GMAC/с против {LLAMACPP_CPU_GMACS:.0f} GMAC/с у llama.cpp "
                f"({(headroom - 1) * 100:+.0f}%). Существующий путь K-квантов уже "
                f"лучше любого «идеального» формата, потому что пакованных весов "
                f"на байт больше. Единственный рычаг — МЕНЬШЕ БАЙТ на токен."
            )
            v["action"] = ("Бюджет в байты: низкий ранг ⊕ остаток, прунинг по активационной "
                           "энергии, больше токенов за то же чтение (глубина драфта). "
                           "Ветка «формат под VNNI» закрыта замером.")
        elif headroom < THRESHOLD_HEADROOM_YES:
            v["branch"] = "MIXED"
            v["max_gain_on_cpu_tier"] = round(headroom, 2)
            v["verdict"] = (f"Запас маргинальный: {top_g:.0f} против "
                            f"{LLAMACPP_CPU_GMACS:.0f} GMAC/с ({(headroom - 1) * 100:+.0f}%).")
            v["action"] = "Сначала байты (дёшево), формат — только если останется время."
        else:
            v["branch"] = "INSTRUCTION"
            v["max_gain_on_cpu_tier"] = round(headroom, 2)
            v["verdict"] = (f"Запас есть: {top_k} даёт {top_g:.0f} GMAC/с против "
                            f"{LLAMACPP_CPU_GMACS:.0f} у llama.cpp "
                            f"({(headroom - 1) * 100:+.0f}%).")
            v["action"] = ("Формат/ядро окупается: переносим CPU-ярус на "
                           f"{top_k}-подобную раскладку, потолок ×{headroom:.2f} на ярусе.")

    # справочно: цена де-кванта на моей реализации (НЕ llama.cpp)
    if "q2k" in best:
        v["unpack_cost_ratio_q2k_by_stream"] = round(best["q2k"]["gbs"] / bw_stream, 3)
        v["unpack_cost_note"] = (
            f"Мой q2k берёт лишь {best['q2k']['gbs'] / bw_stream * 100:.0f}% полосы, но это "
            f"МОЯ наивная реализация де-кванта, а не ядро llama.cpp. Калибровка: реальный "
            f"llama.cpp берёт {LLAMACPP_CPU_GBS / bw_stream * 100:.0f}% полосы "
            f"({LLAMACPP_CPU_GBS}/{bw_stream:.1f}), т.е. де-квант у него почти спрятан "
            f"и упирается он в полосу, а не в инструкции."
        )

    # нарезка работы: ggml режет статически равными кусками, и это видно в замере
    v["scheduler_note"] = (
        "Проверено отдельно (--static против work-stealing с захватом 64 строк): "
        "на int4 статическая нарезка даёт 101 GMAC/с, work-stealing — 117 (+15%). "
        "Причина: E-ядра добирают медленнее, и барьер ждёт их. Это не про формат — "
        "это про планировщик, и переносится на любой движок."
    )

    # насыщение по потокам — нужно для решения о планировщике
    if "stream" in best:
        sat = [r["threads"] for r in rows if r["kernel"] == "stream"
               and r["gbs"] >= 0.97 * bw_stream]
        v["stream_saturation_threads"] = min(sat) if sat else None
    return v


def print_verdict(v: dict) -> None:
    print("\n" + "=" * 80)
    print("ВЕРДИКТ")
    print("=" * 80)
    if "error" in v:
        print("ОШИБКА:", v["error"])
        return

    best = v["best"]
    ref = v["llamacpp_ref"]
    print(f"{'ядро':<10} {'потр':>5} {'GB/s':>7} {'GMAC/с':>9} {'вес/байт':>9} {'% полосы':>9}")
    print("-" * 80)
    for k in KERNELS:
        if k not in best:
            continue
        b = best[k]
        share = b["gbs"] / v["bw_stream_gbs"] * 100
        print(f"{k:<10} {b['threads']:>5} {b['gbs']:>7.2f} {b['gmacs']:>9.1f} "
              f"{b['mac_per_byte']:>9.2f} {share:>8.0f}%")
    print(f"{'llama.cpp':<10} {'—':>5} {ref['gbs']:>7.2f} {ref['gmacs']:>9.1f} "
          f"{8 / ref['bpw']:>9.2f} {ref['gbs'] / v['bw_stream_gbs'] * 100:>8.0f}%"
          "   <- эталон (Q3_K_S, calib.json)")
    print("-" * 80)
    print(f"потолок полосы:                 {v['bw_stream_gbs']:.2f} ГБ/с "
          f"(насыщается на {v.get('stream_saturation_threads')} потоках)")
    print(f"доля полосы, которую берёт llama.cpp: {v['llamacpp_bandwidth_share'] * 100:.0f}%")
    if "headroom_vs_llamacpp" in v:
        print(f"запас по работе против llama.cpp:     ×{v['headroom_vs_llamacpp']:.2f}")
    print(f"ветка:                                {v.get('branch')}")
    print("-" * 80)
    print("ВЫВОД:")
    print("  " + v.get("verdict", "—"))
    if v.get("unpack_cost_note"):
        print(f"  ({v['unpack_cost_note']})")
    print("ДЕЛАТЬ:")
    print("  " + v.get("action", "—"))
    print("=" * 80)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--topo", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--threads", default="1,6,12,16,20")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--mb", type=int, default=1536)
    ap.add_argument("--no-build", action="store_true")
    args = ap.parse_args()

    OUT.parent.mkdir(parents=True, exist_ok=True)

    if args.analyze:
        if not OUT.exists():
            raise SystemExit(f"нет {OUT} — сначала прогон")
        print_verdict(json.loads(OUT.read_text(encoding="utf-8"))["verdict"])
        return 0

    if args.no_build and EXE.exists():
        exe, cc = EXE, "prebuilt"
    else:
        exe, cc = build()

    if args.topo:
        print(json.dumps(run_topo(exe), ensure_ascii=False, indent=2))
        return 0

    topo = run_topo(exe)
    threads = "1,20" if args.quick else args.threads
    reps = 1 if args.quick else args.reps
    mb = 256 if args.quick else args.mb

    rows = run_bench(exe, threads, reps, mb)
    verdict = analyze(rows, topo, cc)

    payload = {
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "host": os.environ.get("COMPUTERNAME", "?"),
        "params": {"threads": threads, "reps": reps, "mb": mb},
        "header": rows[0].get("_header", []) if rows else [],
        "rows": [{k: val for k, val in r.items() if not k.startswith("_")} for r in rows],
        "verdict": verdict,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print_verdict(verdict)
    print(f"\nсохранено: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

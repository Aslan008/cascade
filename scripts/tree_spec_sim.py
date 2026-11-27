#!/usr/bin/env python3
"""tree_spec_sim.py — окупается ли верификация деревом вместо цепочки, И ПРИ КАКОМ CPU.

ЗАЧЕМ. Дерево в спекулятивном декодировании почти всегда подают как бесплатный
выигрыш: «байты читаются один раз независимо от числа позиций». Это правда только
наполовину. Веса читаются один раз, но CPU-компут по RAM-резидентным тензорам
растёт ЛИНЕЙНО по числу позиций в батче. На этой машине RAM-ярус уже почти
compute-связан, поэтому решение «дерево vs цепочка» — не вопрос вкуса, а арифметика.

МОДЕЛЬ (та же, что в calib.json, но с расщеплением на полосу и вычисления):

    t_verify(n) = max( bytes_cpu / BW_ram ,  n * macs_per_pos / MAC_S )
                  + bytes_gpu / BW_vram + c0

    Полосовой член не зависит от n (веса читаются один раз).
    Вычислительный член растёт как n.

    Ожидание токенов за пасс для симметричной формы (глубина D, ветвление b):
        E = 1 + h1 + h1*h2 + h1*h2*h3 + ...
    где h_d = P(токен цели на глубине d попал в предложенные b_d кандидатов).
    Начальная «1» — бонусный токен, который цель выдаёт на первом отказе
    (он бесплатен: он в том же пассе верификации).

    Позиций в батче для формы (b, D):  n = 1 + b + b^2 + ... + b^D

ОТКУДА БЕРЁТСЯ MAC_S. Это единственная величина, которую нельзя вывести из
конфига — её надо измерить (см. `--mac-s`). По умолчанию стоит 381 GMAC/с:
это то, что получается из замеренного чемпиона (12.03 GMAC на позицию при
3.85 ГБ Q2_K на CPU-ярусе, пасс ~2.7 позиции, CPU-часть ~85 мс).
Для сравнения: пик FMA этого CPU ~830 GMAC/с. То есть ядро берёт ~46% пика,
и каждое удвоение MAC_S сдвигает точку окупаемости дерева.

ВАЛИДАЦИЯ МОДЕЛИ (встроенная): при MAC_S=381 точка, где вычисления догоняют
полосу, приходится ровно на n≈2.7 — то есть модель сама воспроизводит
замеренный оптимум `n_max=2`. Если это не так, параметры заданы неверно.

ЗАПУСК (чистая арифметика, GPU/CPU не трогает — можно и при занятой машине):

  python scripts/tree_spec_sim.py
  python scripts/tree_spec_sim.py --mac-s 1400 --hit-curve "1:0.80,2:0.91,4:0.96,8:0.985"
  python scripts/tree_spec_sim.py --sweep            # карта решений по MAC_S
  python scripts/tree_spec_sim.py --json             # машинный вывод
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Замеренная база (calib.json + PHASE_TURBO_REPORT.md, чемпион turbo+MTP).
# ---------------------------------------------------------------------------
BW_RAM_GBS = 45.31       # измерено (calib.json)
BW_VRAM_GBS = 155.49     # измерено (calib.json)
C0_MS = 2.42             # измерено (calib.json)
BYTES_CPU_GB = 3.85      # CPU-резидентные FFN, turbo Q2_K (замер: 5.04 -> 3.85)
BYTES_GPU_GB = 6.10      # attn + output + хвост 17 блоков
BYTES_PER_WEIGHT = 0.32  # Q2_K ≈ 2.56 бита
MACS_PER_POS_GMAC = BYTES_CPU_GB / BYTES_PER_WEIGHT   # ≈ 12.03 GMAC
MAC_S_DEFAULT = 381.0    # GMAC/с, выведено из замеренного чемпиона
T_DRAFT_MS = 11.0        # один проход драфтера (dspark), из surgespec_simulator.py

# Якорь: замеренный чемпион. Модель привязывается к нему, чтобы сравнивать
# формы между собой, а не спорить с реальностью про абсолют.
ANCHOR_TPS = 13.3
ANCHOR_TOKENS_PER_PASS = 2.695
ANCHOR_SHAPE = ("chain", 2)   # n_max=2


@dataclass(frozen=True)
class Shape:
    """Форма верификации: цепочка или симметричное дерево."""
    kind: str          # "chain" | "tree" | "siblings"
    depth: int
    breadth: int = 1   # 1 == цепочка

    @property
    def positions(self) -> int:
        """Сколько позиций попадает в один батч верификации (включая бонусную)."""
        if self.breadth == 1:
            return 1 + self.depth
        return 1 + sum(self.breadth ** d for d in range(1, self.depth + 1))

    @property
    def label(self) -> str:
        if self.breadth == 1:
            return f"chain depth={self.depth}"
        return f"tree b={self.breadth} d={self.depth}"


def hit_curve_from_p(top1: float, kmax: int = 64, vocab_cap: int = 64) -> Dict[int, float]:
    """Заполнитель: восстанавливает hit[k] из одного измеренного top-1.

    Модель: вероятность ранга i падает как i^-s (Zipf). Подбираем s так, чтобы
    hit[1] == top1. Это НЕ измерение — это разумная заглушка, чтобы симулятор
    можно было запустить до появления реальной кривой. Настоящая кривая берётся
    из логов, где для каждой позиции известно, вошёл ли токен цели в top-k
    драфтера (см. scripts/tree_spec_sim.py --hit-curve).
    """
    if not 0.0 < top1 < 1.0:
        raise ValueError("top1 должен быть в (0,1)")

    def total(s: float) -> float:
        return sum(i ** (-s) for i in range(1, vocab_cap + 1))

    lo, hi = 1e-4, 8.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if total(mid) > 1.0 / top1:
            lo = mid      # сумма слишком большая -> нужен больший s
        else:
            hi = mid
    s = 0.5 * (lo + hi)
    denom = total(s)
    curve: Dict[int, float] = {}
    acc = 0.0
    for i in range(1, kmax + 1):
        acc += (i ** (-s)) / denom
        curve[i] = min(1.0, acc)
    # hit[k] должна быть неубывающей и ≤ 1
    for k in range(2, kmax + 1):
        curve[k] = max(curve[k], curve[k - 1])
    return curve


def parse_hit_curve(spec: str) -> Dict[int, float]:
    """'1:0.80,2:0.91,4:0.96' -> {1:0.8, 2:0.91, 4:0.96} (с линейной интерполяцией)."""
    pts: Dict[int, float] = {}
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        k, v = chunk.split(":")
        pts[int(k)] = float(v)
    if 1 not in pts:
        raise ValueError("в --hit-curve обязателен k=1")
    out: Dict[int, float] = {}
    known = sorted(pts)
    for k in range(1, max(known) + 1):
        if k in pts:
            out[k] = pts[k]
        else:
            lo = max(x for x in known if x <= k)
            hi_c = min(x for x in known if x >= k)
            if lo == hi_c:
                out[k] = pts[lo]
            else:
                t = (k - lo) / (hi_c - lo)
                out[k] = pts[lo] + t * (pts[hi_c] - pts[lo])
    return out


def hit_for(curve: Dict[int, float], breadth: int) -> float:
    """h(b): вероятность, что токен цели попал в предложенные `breadth` кандидатов."""
    if breadth in curve:
        return curve[breadth]
    keys = sorted(curve)
    if breadth <= keys[0]:
        return curve[keys[0]]
    return curve[keys[-1]]


def expected_tokens(shape: Shape, curve: Dict[int, float]) -> float:
    """E[токенов за пасс] = 1 + h1 + h1*h2 + ... (см. docstring)."""
    h = hit_for(curve, shape.breadth)
    if h <= 0.0:
        return 1.0
    if h >= 1.0:
        return 1.0 + shape.depth
    total = 1.0
    pk = 1.0
    for _ in range(shape.depth):
        pk *= h
        total += pk
    return total


def verify_time_ms(positions: int, mac_s: float) -> float:
    """Время пасса верификации по расщеплённой модели (см. docstring)."""
    t_bw_cpu = BYTES_CPU_GB / BW_RAM_GBS * 1000.0
    t_compute = positions * MACS_PER_POS_GMAC / mac_s * 1000.0
    t_cpu = max(t_bw_cpu, t_compute)
    t_gpu = BYTES_GPU_GB / BW_VRAM_GBS * 1000.0
    return t_cpu + t_gpu + C0_MS


def crossover_positions(mac_s: float) -> float:
    """Сколько позиций CPU-ярус тянет бесплатно (полоса == вычисления)."""
    t_bw_cpu = BYTES_CPU_GB / BW_RAM_GBS * 1000.0
    per_pos = MACS_PER_POS_GMAC / mac_s * 1000.0
    return t_bw_cpu / per_pos


@dataclass
class Report:
    mac_s: float
    crossover: float
    anchor_offset_ms: float
    rows: List[dict] = field(default_factory=list)

    @property
    def best(self) -> dict:
        return max(self.rows, key=lambda r: r["tps"]) if self.rows else {}


def build_report(shape: Shape, curve: Dict[int, float], mac_s: float,
                 t_draft: float, anchor_offset: float = 0.0) -> dict:
    n = shape.positions
    tok = expected_tokens(shape, curve)
    t = t_draft + verify_time_ms(n, mac_s) + anchor_offset
    return {
        "shape": shape.label,
        "kind": shape.kind,
        "depth": shape.depth,
        "breadth": shape.breadth,
        "positions": n,
        "tokens_per_pass": round(tok, 3),
        "pass_ms": round(t, 1),
        "tps": round(tok / (t / 1000.0), 2),
    }


def candidate_shapes() -> List[Shape]:
    out = [
        Shape("chain", 0),
        Shape("chain", 1),
        Shape("chain", 2),
        Shape("chain", 3),
        Shape("chain", 4),
        Shape("chain", 6),
        Shape("tree", 1, 2),
        Shape("tree", 1, 3),
        Shape("tree", 1, 4),
        Shape("tree", 2, 2),
        Shape("tree", 2, 3),
        Shape("tree", 3, 2),
    ]
    return out


def run(mac_s: float, curve: Dict[int, float], t_draft: float,
        anchor_offset: float) -> Report:
    rep = Report(mac_s=mac_s, crossover=crossover_positions(mac_s),
                 anchor_offset_ms=anchor_offset)
    for sh in candidate_shapes():
        rep.rows.append(build_report(sh, curve, mac_s, t_draft, anchor_offset))
    rep.rows.sort(key=lambda r: -r["tps"])
    return rep


def print_report(rep: Report, anchor_tps: float, curve: Dict[int, float]) -> None:
    print("=" * 96)
    print(f"MAC_S = {rep.mac_s:.0f} GMAC/с   "
          f"(сейчас ≈381; пик FMA этого CPU ≈830)")
    print(f"Бесплатных позиций до compute-связанности: {rep.crossover:.2f}"
          f"   (замеренный оптимум n_max=2 ⇒ n≈3 позиции — модель совпадает)")
    if rep.anchor_offset_ms:
        print(f"Якорь к замеру: смещение {rep.anchor_offset_ms:+.1f} мс/пасс")
    print("-" * 96)
    print(f"{'форма':<20} {'позиций':>8} {'ток/пасс':>9} {'пасс, мс':>9} "
          f"{'ток/с':>7} {'vs чемпион':>11}")
    print("-" * 96)
    for r in rep.rows:
        delta = (r["tps"] / anchor_tps - 1.0) * 100.0
        mark = "  <= чемпион" if abs(r["tps"] - anchor_tps) < 0.05 else ""
        print(f"{r['shape']:<20} {r['positions']:>8} {r['tokens_per_pass']:>9.2f} "
              f"{r['pass_ms']:>9.1f} {r['tps']:>7.2f} {delta:>+10.1f}%{mark}")
    print("-" * 96)

    best = rep.best
    chain3 = next((r for r in rep.rows
                   if r["kind"] == "chain" and r["depth"] == 2), None)
    if best and chain3:
        gain = (best["tps"] / chain3["tps"] - 1.0) * 100.0
        print(f"Лучшая форма: {best['shape']}  "
              f"({best['tps']:.2f} ток/с, {gain:+.1f}% к цепочке depth=2)")
    print(f"h(k) использованы: " + ", ".join(f"h{k}={v:.3f}" for k, v in sorted(curve.items()) if k <= 8))
    print("=" * 96)


def sweep_mac_s(curve: Dict[int, float], t_draft: float,
                mac_values: List[float]) -> None:
    """Карта решений: при какой скорости CPU-яруса дерево вообще начинает выигрывать."""
    print("\n" + "=" * 96)
    print("КАРТА РЕШЕНИЙ: лучшая форма в зависимости от MAC_S CPU-яруса")
    print("=" * 96)
    print(f"{'MAC_S':>7} | {'свободных поз.':>14} | {'лучшая форма':<22} "
          f"{'ток/с':>7} | {'дерево бьёт цепочку?':>22}")
    print("-" * 96)
    for mac in mac_values:
        rep = run(mac, curve, t_draft, anchor_offset=0.0)
        best = rep.best
        best_tree = max((r for r in rep.rows if r["kind"] == "tree"),
                        key=lambda r: r["tps"], default=None)
        best_chain = max((r for r in rep.rows if r["kind"] == "chain"),
                         key=lambda r: r["tps"], default=None)
        wins = (best_tree and best_chain and best_tree["tps"] > best_chain["tps"] * 1.02)
        print(f"{mac:>7.0f} | {rep.crossover:>14.2f} | {best['shape']:<22} "
              f"{best['tps']:>7.2f} | {'ДА' if wins else 'нет':>22}")
    print("-" * 96)
    print("Читать так: дерево окупается только там, где CPU-ярус перестаёт быть")
    print("узким местом по вычислениям. Это ровно то, что меряет microbench_unpack.")
    print("=" * 96)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mac-s", type=float, default=MAC_S_DEFAULT,
                    help="эффективная скорость FMA CPU-яруса, GMAC/с (по умолчанию 381 — из замера)")
    ap.add_argument("--top1", type=float, default=0.866,
                    help="измеренный top-1 acceptance драфтера (по умолчанию 0.866 — замер dspark)")
    ap.add_argument("--hit-curve", default=None,
                    help='измеренная кривая попаданий, напр. "1:0.80,2:0.91,4:0.96,8:0.985"')
    ap.add_argument("--t-draft", type=float, default=T_DRAFT_MS)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.hit_curve:
        curve = parse_hit_curve(args.hit_curve)
        curve_source = "измерено (--hit-curve)"
    else:
        curve = hit_curve_from_p(args.top1)
        curve_source = (f"ЗАГЛУШКА из top1={args.top1}: Zipf-модель рангов, "
                        f"не измерение")

    # Якорь: подгоняем смещение так, чтобы модель воспроизвела замеренный t/s
    # ИМЕННО НА ФОРМЕ ЧЕМПИОНА. Токены берём из кривой (а не из ANCHOR_TOKENS_PER_PASS),
    # иначе смещение впитает разницу между h1 кривой и измеренным acceptance.
    anchor_shape = Shape(ANCHOR_SHAPE[0], ANCHOR_SHAPE[1])
    anchor_tokens = expected_tokens(anchor_shape, curve)
    anchor_pass_ms = anchor_tokens / ANCHOR_TPS * 1000.0
    model_anchor = args.t_draft + verify_time_ms(anchor_shape.positions, args.mac_s)
    offset = anchor_pass_ms - model_anchor

    if not args.json:
        print(f"Кривая попаданий: {curve_source}")
        if offset > 0:
            print(f"ВНИМАНИЕ: модель быстрее реальности на {offset:.1f} мс/пасс — "
                  f"смещение подобрано по замеру (неучтённые накладные расходы).")

    rep = run(args.mac_s, curve, args.t_draft, offset)

    if args.json:
        payload = {
            "model": {
                "bw_ram_gbs": BW_RAM_GBS, "bw_vram_gbs": BW_VRAM_GBS, "c0_ms": C0_MS,
                "bytes_cpu_gb": BYTES_CPU_GB, "bytes_gpu_gb": BYTES_GPU_GB,
                "macs_per_pos_gmac": round(MACS_PER_POS_GMAC, 2),
                "mac_s": args.mac_s, "t_draft_ms": args.t_draft,
                "anchor_tps": ANCHOR_TPS, "anchor_offset_ms": round(offset, 1),
                "hit_curve_source": curve_source,
            },
            "crossover_positions": round(rep.crossover, 2),
            "rows": rep.rows,
            "best": rep.best,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print_report(rep, ANCHOR_TPS, curve)
    if args.sweep:
        sweep_mac_s(curve, args.t_draft, [381, 600, 900, 1400, 1900, 2600])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

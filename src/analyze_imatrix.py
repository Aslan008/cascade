"""Rank FFN blocks by quantization sensitivity from imatrix statistics.

Input: output of `llama-imatrix --show-statistics`.
Idea: a block is a *safe* Q2_K candidate when its FFN activations are small
(low Σ(Act²) -> quantization error propagates less) AND spread out (high
normalized entropy -> no few dominant channels that low-bit quants destroy).

Score = normalized rank of Σ(Act²) + normalized rank of (1 - entropy).
Lower score = safer to compress.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINE_RE = re.compile(
    r"^\s*(\d+)\s+(ffn_\w+)\s+([\d.]+)\s+[\d.-]+\s+[\d.-]+\s+[\d.-]+\s+[\d.-]+\s+"
    r"[\d.]+%\s+\d+\s+([\d.]+)\s+([\d.]+)%")


def parse(path: Path) -> dict[int, dict[str, tuple[float, float]]]:
    """layer -> {tensor: (sum_act_sq, entropy_norm_pct)}"""
    out: dict[int, dict[str, tuple[float, float]]] = {}
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = re.sub(r"^\d+\.\d+\.\d+\.\d+\s+I\s+", "", raw)
        m = LINE_RE.match(line)
        if not m:
            continue
        layer, tensor, act, _ent, ent_norm = m.groups()
        out.setdefault(int(layer), {})[tensor] = (float(act), float(ent_norm))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", default=str(ROOT / "bench" / "results" / "imatrix_stats.txt"))
    ap.add_argument("--n-layer", type=int, default=64)
    ap.add_argument("--cpu-hi", type=int, default=46,
                    help="last CPU-resident block (only these are worth compressing)")
    ap.add_argument("--pick", type=int, default=30,
                    help="how many safest blocks to select for Q2_K")
    ap.add_argument("--out", default=str(ROOT / "configs" / "light_turbo_types.txt"))
    ap.add_argument("--quant", default="q2_K")
    args = ap.parse_args()

    data = parse(Path(args.stats))
    if not data:
        print("не удалось разобрать статистику — проверьте формат файла")
        return 1

    rows = []
    for layer in range(args.n_layer):
        d = data.get(layer, {})
        acts = [v[0] for v in d.values()]
        ents = [v[1] for v in d.values()]
        if not acts:
            continue
        rows.append((layer, sum(acts) / len(acts), sum(ents) / len(ents)))

    n = len(rows)
    by_act = {r[0]: i for i, r in enumerate(sorted(rows, key=lambda r: r[1]))}
    by_ent = {r[0]: i for i, r in enumerate(sorted(rows, key=lambda r: -r[2]))}
    scored = sorted(((by_act[l] / n + by_ent[l] / n, l, a, e) for l, a, e in rows))

    print(f"{'ранг':>4} {'слой':>4} {'Σ(Act²) ср.':>12} {'энтропия':>9}  безопасность")
    for i, (score, layer, act, ent) in enumerate(scored):
        mark = ""
        if layer > args.cpu_hi:
            mark = "  (на GPU — не жмём)"
        print(f"{i:>4} {layer:>4} {act:>12.1f} {ent:>8.1f}%  {1 - score/2:>6.1%}{mark}")

    # Only CPU-resident blocks are worth compressing (GPU-side reads are cheap).
    candidates = [l for _, l, _, _ in scored if l <= args.cpu_hi][:args.pick]
    candidates.sort()
    lines = [f"blk.{i}.{t}={args.quant}"
             for i in candidates for t in ("ffn_up", "ffn_gate", "ffn_down")]
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="ascii")
    print(f"\nвыбрано {len(candidates)} блоков для {args.quant}: {candidates}")
    print(f"остаются Q3_K на CPU: "
          f"{[i for i in range(args.cpu_hi + 1) if i not in candidates]}")
    print(f"-> {args.out} ({len(lines)} тензоров)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

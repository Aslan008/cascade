"""kaskad-turbo: one-command selective re-quant pipeline for any dense GGUF.

Pipeline (proven in the turbo phase on Qwen3.6-27B):
  1. Plan the split -> which FFN blocks live on CPU.
  2. Collect an importance matrix (llama-imatrix, wiki.train.raw, hybrid split).
  3. Re-quantize ONLY the CPU-resident ffn_(up|gate|down) tensors to --type
     (default q2_K) with the imatrix; everything else keeps its quant.
  4. Perplexity gate: base vs turbo on wiki.test.raw, same config; report delta.

Usage:
    python src\\kaskad-turbo.py --model "D:\\...\\model.gguf" [--type q2_K]
        [--ctx 8192] [--chunks 100] [--imatrix-chunks 200] [--out-dir D:\\kaskad-turbo]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kaskad_plan.ggufmeta import model_slug, read_model  # noqa: E402
from kaskad_plan.hardware import load_calib, load_overheads, probe  # noqa: E402
from kaskad_plan.planner import make_plan  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "bench" / "wiki.train.raw"
TEST = ROOT / "bench" / "wiki.test.raw"


def run(cmd: list[str], log: Path) -> int:
    print(f"  -> {' '.join(str(c) for c in cmd[:3])} ... (лог: {log.name})")
    with open(log, "w", encoding="utf-8") as f:
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode


def final_ppl(log: Path) -> float | None:
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if "Final estimate: PPL =" in line:
            return float(line.split("PPL =")[1].split("+/-")[0])
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="kaskad-turbo")
    ap.add_argument("--model", required=True)
    ap.add_argument("--type", default="q2_K", help="target quant for CPU FFN")
    ap.add_argument("--base-type", default=None,
                    help="llama-quantize base TYPE (default: from file name)")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--chunks", type=int, default=100, help="ppl chunks")
    ap.add_argument("--imatrix-chunks", type=int, default=200)
    ap.add_argument("--out-dir", default=r"D:\kaskad-turbo")
    ap.add_argument("--llama-dir", default=r"C:\llama")
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--skip-ppl", action="store_true")
    args = ap.parse_args(argv)

    exe = Path(args.llama_dir)
    model = read_model(args.model)
    base_type = args.base_type or model.quant
    if not base_type:
        print("не удалось определить базовый квант из имени файла — задайте --base-type")
        return 1

    hw = probe()
    if hw.vram_used_mib > 500:
        print(f"GPU занят ({hw.vram_used_mib} MiB) — остановите сервер и повторите")
        return 1
    if not TRAIN.exists() or not TEST.exists():
        print(f"нужны корпуса {TRAIN.name}/{TEST.name} в bench/ (wikitext-2-raw)")
        return 1

    calib = load_calib(ROOT / "calib.json")
    plan = make_plan(model, None, args.ctx, hw, calib,
                     overheads=load_overheads(ROOT / "bench" / "model_overheads.json"))

    # Determine which tensors to re-quantize and how to run imatrix/perplexity.
    if model.is_moe:
        if not plan.n_cpu_moe:
            print("модель целиком помещается в VRAM — турбо-квант не нужен")
            return 0
        cpu_layers = list(range(plan.n_cpu_moe))
        # MoE: target expert stacks (ffn_*_exps), NOT shared experts (shexp).
        # Shared experts are small and always active — keep at original quant.
        tensor_suffixes = ("ffn_up_exps", "ffn_gate_exps", "ffn_down_exps")
        print(f"план (MoE): эксперты слоёв 0..{plan.n_cpu_moe - 1} на CPU "
              f"(--n-cpu-moe {plan.n_cpu_moe}) -> квантуем их в {args.type}")
    else:
        if not plan.ot_pattern:
            print("модель целиком помещается в VRAM — турбо-квант не нужен")
            return 0
        cpu_layers = list(range(plan.cpu_lo, plan.cpu_hi + 1))
        tensor_suffixes = ("ffn_up", "ffn_gate", "ffn_down")
        print(f"план: FFN-блоки {plan.cpu_lo}..{plan.cpu_hi} на CPU -> "
              f"квантуем их в {args.type}")

    slug = model_slug(args.model)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logs = ROOT / "bench" / "results"

    # 1. imatrix (cached per model)
    imatrix = out_dir / f"{slug}.imatrix"
    if imatrix.exists():
        print(f"imatrix уже есть: {imatrix.name}")
    else:
        print(f"[1/3] importance-матрица ({args.imatrix_chunks} чанков, ~10 мин)...")
        imatrix_cmd = [exe / "llama-imatrix.exe", "-m", args.model, "-f", str(TRAIN),
                       "--chunks", str(args.imatrix_chunks), "-ngl", "99",
                       "-fa", "on", "-c", "512", "-b", "512", "-ub", "512",
                       "-t", str(args.threads), "-o", str(imatrix)]
        if model.is_moe:
            imatrix_cmd += ["--n-cpu-moe", str(plan.n_cpu_moe)]
        else:
            imatrix_cmd += ["-ot", plan.ot_pattern]
        rc = run(imatrix_cmd, logs / f"turbo_{slug}_imatrix.log")
        if rc != 0 or not imatrix.exists():
            print("imatrix не собрался — см. лог")
            return 1

    # 2. selective re-quant
    tt_file = ROOT / "configs" / f"{slug}_turbo_types.txt"
    lines = [f"blk.{i}.{t}={args.type}"
             for i in cpu_layers
             for t in tensor_suffixes]
    tt_file.write_text("\n".join(lines) + "\n", encoding="ascii")
    out_gguf = out_dir / f"{slug}-turbo-{args.type.lower()}.gguf"
    print(f"[2/3] переквант {len(lines)} тензоров -> {out_gguf.name} ...")
    rc = run([exe / "llama-quantize.exe", "--allow-requantize",
              "--imatrix", str(imatrix), "--tensor-type-file", str(tt_file),
              args.model, str(out_gguf), base_type, str(args.threads)],
             logs / f"turbo_{slug}_quantize.log")
    if rc != 0 or not out_gguf.exists():
        print("квантование упало — см. лог")
        return 1
    print(f"  готово: {out_gguf.stat().st_size / 1e9:.2f} ГБ "
          f"(было {model.file_size / 1e9:.2f})")

    # 3. perplexity gate
    if args.skip_ppl:
        print("[3/3] ppl-контроль пропущен (--skip-ppl)")
        return 0
    print(f"[3/3] perplexity-контроль ({args.chunks} чанков x2, ~8 мин)...")
    ppls: dict[str, float | None] = {}
    for tag, mpath in (("base", args.model), ("turbo", str(out_gguf))):
        log = logs / f"turbo_{slug}_ppl_{tag}.log"
        ppl_cmd = [exe / "llama-perplexity.exe", "-m", mpath, "-f", str(TEST),
                    "-ngl", "99", "-fa", "on",
                    "-ctk", "q8_0", "-ctv", "q8_0",
                    "-c", "512", "-b", "512", "-ub", "512",
                    "-t", str(args.threads), "--chunks", str(args.chunks)]
        if model.is_moe:
            ppl_cmd += ["--n-cpu-moe", str(plan.n_cpu_moe)]
        else:
            ppl_cmd += ["-ot", plan.ot_pattern]
        run(ppl_cmd, log)
        ppls[tag] = final_ppl(log)
        print(f"  {tag}: PPL = {ppls[tag]}")

    if ppls["base"] and ppls["turbo"]:
        delta = (ppls["turbo"] - ppls["base"]) / ppls["base"] * 100
        verdict = "OK" if delta <= 5 else "ВЫСОКАЯ ЦЕНА — решайте сами"
        print(f"\nΔppl = {delta:+.1f}%  [{verdict}]")
    print(f"\nзапуск турбо-модели:\n  python src\\kaskad-run.py --profile coding "
          f"--model \"{out_gguf}\"")
    if model.is_moe:
        print("  (MoE турбо: эксперты CPU-резид. слоёв переквантованы; "
              "shared experts и GPU-эксперты — без изменений)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

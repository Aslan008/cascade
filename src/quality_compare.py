"""Side-by-side quality comparison of two model files (greedy, as really run).

Launches each model through the same kaskad-run code path (known-good config +
MTP if present), generates the same prompts at temp 0, and writes a readable
side-by-side with a per-prompt similarity ratio. Objective quality is perplexity
(measured separately); this shows real-world output equivalence.
"""
from __future__ import annotations

import argparse
import difflib
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kaskad_plan.ggufmeta import read_model  # noqa: E402
from kaskad_plan.hardware import (get_known_good, load_calib,  # noqa: E402
                                  load_overheads, probe)
from kaskad_plan.planner import make_plan  # noqa: E402
from kaskad_run import build_server_cmd, wait_health  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PORT = 8097

PROMPTS = [
    ("код", "Напиши на Python функцию бинарного поиска с обработкой краёв и парой тестов."),
    ("рассуждение", "Три коробки: одна с яблоками, одна с грушами, одна смешанная — все подписаны неверно. "
                    "Сколько фруктов нужно достать, чтобы всё исправить? Объясни."),
    ("русский текст", "Объясни простыми словами, почему небо голубое."),
    ("математика", "Реши уравнение 2x^2 - 8x + 6 = 0 и покажи шаги."),
    ("факт+формат", "Перечисли 5 планет Солнечной системы по возрастанию расстояния от Солнца, таблицей."),
    ("англ/перевод", "Translate to English and keep it concise: «Скорость чтения памяти ограничивает генерацию»."),
]


def complete(prompt: str, n_predict: int) -> str:
    body = json.dumps({"prompt": prompt, "n_predict": n_predict,
                       "temperature": 0, "seed": 1, "cache_prompt": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", data=body,
                                 headers={"Content-Type": "application/json; charset=utf-8"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["content"]


def run_model(path: str, ctx: int, n_predict: int, llama_dir: str) -> dict:
    calib = load_calib(ROOT / "calib.json")
    overheads = load_overheads(ROOT / "bench" / "model_overheads.json")
    model = read_model(path)
    hw = probe()
    kg = get_known_good(overheads, model.file_size, ctx)
    plan = make_plan(model, None, ctx, hw, calib, overheads=overheads,
                     force_tail=(kg.get("n_gpu_tail") if kg else None))
    mtp_n_max = (kg.get("mtp_n_max") if kg else None) or 2
    cmd = build_server_cmd(llama_dir, model, plan, [], PORT, mtp_n_max=mtp_n_max)
    log = ROOT / "bench" / "results" / f"qcmp_{Path(path).stem}.log"
    print(f"[{Path(path).name}] запуск (хвост {plan.n_gpu_tail}, "
          f"MTP={'да' if model.has_mtp else 'нет'})...")
    proc = subprocess.Popen(cmd, stdout=open(log, "w", encoding="utf-8"),
                            stderr=subprocess.STDOUT)
    outputs = {}
    try:
        if not wait_health(PORT, timeout_s=420):
            raise RuntimeError(f"server for {path} failed health check; see {log}")
        for tag, p in PROMPTS:
            outputs[tag] = complete(p, n_predict)
            print(f"  [{tag}] {len(outputs[tag])} символов")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        time.sleep(2)
    return outputs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact", default=r"D:\kaskad-turbo\Qwen3.6-27B-Q3_K_S-mtp.gguf")
    ap.add_argument("--turbo", default=r"D:\kaskad-turbo\Qwen3.6-27B-turbo-imx-mtp.gguf")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--n", type=int, default=220)
    ap.add_argument("--llama-dir", default=r"C:\llama")
    args = ap.parse_args()

    a = run_model(args.exact, args.ctx, args.n, args.llama_dir)
    b = run_model(args.turbo, args.ctx, args.n, args.llama_dir)

    lines = ["# Сравнение качества: точная ткань vs турбо\n",
             f"Промпты × greedy(temp 0), n={args.n}. Точная ткань — эталон "
             "(качество исходного Q3_K_S); турбо — +3.6% perplexity.\n",
             "| Категория | Схожесть текста | Совпадает дословно |",
             "|---|---|---|"]
    ratios = []
    for tag, _ in PROMPTS:
        ratio = difflib.SequenceMatcher(None, a[tag], b[tag]).ratio()
        ratios.append(ratio)
        lines.append(f"| {tag} | {ratio*100:.0f}% | {'да' if a[tag]==b[tag] else 'нет'} |")
    lines.append(f"\nСредняя схожесть: **{sum(ratios)/len(ratios)*100:.0f}%**\n")

    for tag, prompt in PROMPTS:
        lines += [f"\n## {tag}\n", f"**Промпт:** {prompt}\n",
                  "**Точная ткань (эталон):**", "```", a[tag].strip(), "```",
                  "**Турбо (+3.6% ppl):**", "```", b[tag].strip(), "```"]
    out = ROOT / "reports" / "QUALITY_COMPARE.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nсредняя схожесть {sum(ratios)/len(ratios)*100:.0f}% -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

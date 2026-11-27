"""Lossless invariant check (phase 2).

Generates greedy completions (temp 0, fixed seed, n=256) for 10 fixed prompts
in several server configurations and compares the texts byte-for-byte:

  ref_cpu  -- stock llama-server, -ngl 0, same KV quant (isolates *placement*)
  cascade  -- full Kaskad split (kaskad_plan, ctx 8192)        [default pair]
  ref_f16  -- stock CPU with f16 KV (isolates the KV-quant factor) [--with-f16]
  spec     -- cascade + speculative draft, ctx 4096                [--with-spec]

The acceptance gate is ref_cpu == cascade on 10/10 prompts. Any mismatch is a
phase blocker. Outputs go to bench/results/lossless/<mode>/p##.txt plus
summary.json; exit code 1 on gate failure.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kaskad_plan.ggufmeta import read_model  # noqa: E402
from kaskad_plan.hardware import load_calib, probe  # noqa: E402
from kaskad_plan.planner import make_plan  # noqa: E402

DEFAULT_MODEL = r"D:\LLM Models\Qwen3.6-27B-Q3_K_S.gguf"
DEFAULT_DRAFT = r"D:\LLM Models\Qwen3.5-0.8B.Q4_K_M.gguf"
OUT_DIR = ROOT / "bench" / "results" / "lossless"

ALL_PROMPTS = [
    "Напиши на Python класс LRU-кэша с тестами и подробными комментариями.",
    "Write a JavaScript function that flattens a deeply nested array without recursion.",
    "Объясни разницу между процессом и потоком в операционной системе.",
    "Сократи дробь 1848/3276 и покажи все шаги решения.",
    "Write a SQL query returning the top 3 salaries per department, with a short explanation.",
    "Переведи на английский: «Скорость чтения памяти ограничивает скорость генерации токенов».",
    "Напиши регулярное выражение для проверки IPv4-адреса и объясни каждую часть.",
    "List the first 12 Fibonacci numbers, then explain the recurrence relation.",
    "Напиши docker-compose.yml для веб-приложения на Flask с базой PostgreSQL.",
    "Prove that the sum of two even integers is always even.",
]
PROMPTS = list(ALL_PROMPTS)


# Aliases let the same config run twice (determinism checks): cascade2 etc.
MODE_ALIASES = {"cascade2": "cascade", "ref_cpu2": "ref_cpu",
                "spec_base2": "spec_base", "mtp2": "mtp", "mtp_base2": "mtp_base"}

MTP_MODEL = r"D:\kaskad-turbo\Qwen3.6-27B-Q3_K_S-mtp.gguf"
MTP_OT = r"blk\.([0-9]|[1-4][0-9]|5[0-3])\.ffn_(up|gate|down)=CPU"  # tail N=10


def server_cmd_for_mode(mode: str, llama_dir: str, model, draft, calib, hw) -> list[str]:
    mode = MODE_ALIASES.get(mode, mode)
    exe = str(Path(llama_dir) / "llama-server.exe")
    base = [exe, "-m", model.path, "-fa", "on", "-t", "20",
            "--host", "127.0.0.1", "--port", "8090"]
    if mode == "ref_cpu":
        return base + ["-ngl", "0", "-c", "8192", "-ctk", "q8_0", "-ctv", "q8_0"]
    if mode == "ref_f16":
        return base + ["-ngl", "0", "-c", "8192"]
    if mode == "cascade":
        from kaskad_plan.hardware import load_overheads, get_known_good
        overheads = load_overheads(ROOT / "bench" / "model_overheads.json")
        kg = get_known_good(overheads, model.file_size, 8192)
        force_tail = kg.get("n_gpu_tail") if kg else None
        plan = make_plan(model, None, 8192, hw, calib, overheads=overheads,
                         force_tail=force_tail)
        cmd = base + ["-ngl", "99", "-c", "8192", "-ctk", "q8_0", "-ctv", "q8_0"]
        if plan.ot_pattern:
            cmd += ["-ot", plan.ot_pattern]
        if plan.n_cpu_moe:
            cmd += ["--n-cpu-moe", str(plan.n_cpu_moe)]
        return cmd
    if mode in ("mtp", "mtp_base"):
        # Transplanted native MTP head; same model file with/without the
        # draft-mtp speculative path (isolates MTP itself).
        cmd = [exe, "-m", MTP_MODEL, "-fa", "on", "-t", "20",
               "--host", "127.0.0.1", "--port", "8090",
               "-ngl", "99", "-c", "8192", "-np", "1", "-ctxcp", "2",
               "-ctk", "q8_0", "-ctv", "q8_0", "-ot", MTP_OT]
        if mode == "mtp":
            cmd += ["--spec-type", "draft-mtp",
                    "--spec-draft-n-max", "3", "--spec-draft-n-min", "1"]
        return cmd
    if mode in ("spec14", "spec14_base"):
        # Reproduce the phase-0 B5 working point: tail N=14, ctx 4096. Tighter
        # than the planner default reserve, but measured stable in phase 0.
        from kaskad_plan.rangeregex import ffn_cpu_pattern
        cmd = base + ["-ngl", "99", "-c", "4096", "-ctk", "q8_0", "-ctv", "q8_0",
                      "-ot", ffn_cpu_pattern(0, 49)]
        if mode == "spec14":
            cmd += ["-md", draft.path, "-ngld", "99",
                    "--spec-type", "draft-simple",
                    "--spec-draft-n-max", "2", "--spec-draft-n-min", "1"]
        return cmd
    if mode in ("spec", "spec_base"):
        # spec_base uses the *same* split/ctx as spec (plan budgets for the
        # draft either way) so the only difference is speculation itself.
        plan = make_plan(model, draft, 4096, hw, calib)
        cmd = base + ["-ngl", "99", "-c", "4096", "-ctk", "q8_0", "-ctv", "q8_0"]
        if plan.ot_pattern:
            cmd += ["-ot", plan.ot_pattern]
        if mode == "spec":
            cmd += ["-md", draft.path, "-ngld", "99",
                    "--spec-type", "draft-simple",
                    "--spec-draft-n-max", "2", "--spec-draft-n-min", "1"]
        return cmd
    raise ValueError(mode)


def wait_health(port: int = 8090, timeout_s: int = 300) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if json.loads(r.read()).get("status") == "ok":
                    return True
        except OSError:
            pass
        time.sleep(2)
    return False


def complete(prompt: str, n_predict: int, port: int = 8090) -> tuple[str, float]:
    body = json.dumps({
        "prompt": prompt, "n_predict": n_predict,
        "temperature": 0, "seed": 1, "cache_prompt": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion", data=body,
        headers={"Content-Type": "application/json; charset=utf-8"})
    with urllib.request.urlopen(req, timeout=1200) as r:
        data = json.loads(r.read())
    return data["content"], data["timings"]["predicted_per_second"]


def run_mode(mode: str, n_predict: int, llama_dir: str, model, draft,
             calib, hw, log_dir: Path) -> list[str]:
    cmd = server_cmd_for_mode(mode, llama_dir, model, draft, calib, hw)
    print(f"[{mode}] starting server...")
    log = open(log_dir / f"server_{mode}.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    texts: list[str] = []
    try:
        if not wait_health():
            raise RuntimeError(f"{mode}: server failed health check")
        mode_dir = OUT_DIR / mode
        mode_dir.mkdir(parents=True, exist_ok=True)
        tps_all = []
        for i, p in enumerate(PROMPTS, 1):
            text, tps = complete(p, n_predict)
            (mode_dir / f"p{i:02d}.txt").write_text(text, encoding="utf-8")
            texts.append(text)
            tps_all.append(tps)
            print(f"[{mode}] p{i:02d}: {len(text)} chars, {tps:.2f} t/s")
        print(f"[{mode}] median {sorted(tps_all)[len(tps_all) // 2]:.2f} t/s")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
        time.sleep(2)
    return texts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="verify_lossless")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--draft", default=DEFAULT_DRAFT)
    ap.add_argument("--llama-dir", default=r"C:\llama")
    ap.add_argument("--n", type=int, default=256, help="tokens per prompt")
    ap.add_argument("--with-spec", action="store_true")
    ap.add_argument("--with-f16", action="store_true")
    ap.add_argument("--modes", help="comma-separated mode list; first is the "
                    "baseline (overrides --with-*)")
    ap.add_argument("--prompts", help="comma-separated 1-based prompt subset")
    args = ap.parse_args(argv)

    calib = load_calib(ROOT / "calib.json")
    model = read_model(args.model)
    hw = probe()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.modes:
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    else:
        modes = ["ref_cpu", "cascade"]
        if args.with_f16:
            modes.append("ref_f16")
        if args.with_spec:
            modes.append("spec")

    need_draft = any(MODE_ALIASES.get(m, m) in ("spec", "spec_base", "spec14",
                                                "spec14_base") for m in modes)
    draft = read_model(args.draft) if need_draft else None

    if args.prompts:
        keep = sorted({int(i) for i in args.prompts.split(",")})
        del PROMPTS[:]  # noqa: keep module-level list object, filter in place
        PROMPTS.extend(ALL_PROMPTS[i - 1] for i in keep)

    results: dict[str, list[str]] = {}
    for mode in modes:
        results[mode] = run_mode(mode, args.n, args.llama_dir, model, draft,
                                 calib, hw, OUT_DIR)

    baseline = modes[0]
    ref = results[baseline]
    summary: dict[str, object] = {"n_predict": args.n, "prompts": len(PROMPTS)}
    gate_ok = True
    for mode in modes[1:]:
        matches = [a == b for a, b in zip(ref, results[mode])]
        summary[f"{baseline}_vs_{mode}"] = {
            "identical": sum(matches),
            "total": len(matches),
            "mismatched_prompts": [i + 1 for i, m in enumerate(matches) if not m],
        }
        verdict = f"{sum(matches)}/{len(matches)}"
        print(f"{baseline} vs {mode}: {verdict} identical")
        if baseline == "ref_cpu" and mode == "cascade" and not all(matches):
            gate_ok = False

    sum_name = f"summary_{'__'.join(modes)}.json"
    (OUT_DIR / sum_name).write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(f"summary -> {OUT_DIR / sum_name}")
    if not gate_ok:
        print("LOSSLESS GATE FAILED: cascade output differs from stock CPU reference")
        return 1
    print("LOSSLESS GATE PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

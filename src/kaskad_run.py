"""kaskad-run: profile-based launcher for the planned llama-server (phase 2).

Plans tensor placement via kaskad_plan for the profile's context size, starts
llama-server with the profile's sampler defaults, waits for /health and keeps
serving until Ctrl+C.
"""
from __future__ import annotations

import argparse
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

ROOT = Path(__file__).resolve().parents[1]
OVERHEADS_PATH = ROOT / "bench" / "model_overheads.json"
DEFAULT_MODEL = r"D:\kaskad-turbo\Qwen3.6-27B-turbo-imx.gguf"
LOCAL_LLAMA_DIR = ROOT / "llama.cpp" / "build" / "bin" / "Release"
DEFAULT_LLAMA_DIR = str(LOCAL_LLAMA_DIR if (LOCAL_LLAMA_DIR / "llama-server.exe").exists() else Path(r"C:\llama"))

# Sampler defaults per profile; chat follows Qwen3.6 recommendations.
PROFILES: dict[str, dict] = {
    "coding": {
        "ctx": 8192,
        "sampler": ["--temp", "0.2", "--top-p", "0.9", "--top-k", "20"],
        "reasoning": "on",
        "reasoning_format": "deepseek",
    },
    "chat": {
        "ctx": 8192,
        "sampler": ["--temp", "0.6", "--top-p", "0.95", "--top-k", "20",
                    "--presence-penalty", "1.5"],
        "reasoning": "auto",
        "reasoning_format": "deepseek",
    },
    "fast": {
        "ctx": 8192,
        "sampler": ["--temp", "0.2", "--top-p", "0.9", "--top-k", "20"],
        "reasoning": "off",
        "reasoning_format": "none",
    },
    "longctx": {
        "ctx": 32768,
        "sampler": ["--temp", "0.6", "--top-p", "0.95", "--top-k", "20"],
        "reasoning": "auto",
        "reasoning_format": "deepseek",
    },
    # Two parallel slots: weight reads amortize across requests (throughput
    # mode for agents/batch jobs). MTP is auto-disabled here (slower with np>1).
    "batch": {
        "ctx": 8192,
        "np": 2,
        "sampler": ["--temp", "0.2", "--top-p", "0.9", "--top-k", "20"],
        "reasoning": "off",
        "reasoning_format": "none",
    },
}


TEMPLATE_PATH = ROOT / "configs" / "qwen_chat_template.jinja"


def build_server_cmd(llama_dir: str, model, plan, profile_args: list[str],
                     port: int, draft=None, n_parallel: int = 1,
                     mtp_n_max: int = 2, enable_mtp: bool = False,
                     reasoning: str | None = None,
                     reasoning_format: str | None = None,
                     reasoning_budget: int | None = None,
                     enable_cdcl: bool = True) -> list[str]:
    cmd = [str(Path(llama_dir) / "llama-server.exe"),
           "-m", model.path, "-ngl", "99"]
    if plan.ot_pattern:
        cmd += ["-ot", plan.ot_pattern]
    if plan.n_cpu_moe:
        cmd += ["--n-cpu-moe", str(plan.n_cpu_moe)]
    kv_quant = getattr(plan, "kv_quant", "q8_0")
    cmd += ["-fa", "on", "-c", str(plan.ctx), "-np", str(n_parallel),
            "-ctk", kv_quant, "-ctv", kv_quant,
            "-t", str(plan.threads)]
    if n_parallel == 1:
        cmd += ["--poll", "100", "--cache-prompt", "-sps", "0.0"]
    cmd += ["--host", "127.0.0.1", "--port", str(port)]
    if TEMPLATE_PATH.exists():
        cmd += ["--chat-template-file", str(TEMPLATE_PATH)]
    if reasoning:
        cmd += ["--reasoning", reasoning]
    if reasoning_format:
        cmd += ["--reasoning-format", reasoning_format]
    if reasoning_budget is not None:
        cmd += ["--reasoning-budget", str(reasoning_budget)]
    is_pq2 = getattr(model, "quant", None) == "PQ2_0"
    use_mtp = enable_mtp and getattr(model, "has_mtp", False) and n_parallel == 1 and not is_pq2
    if use_mtp:
        cmd += ["--spec-type", "draft-mtp",
                "--spec-draft-n-max", str(mtp_n_max), "--spec-draft-n-min", "1",
                "-ctxcp", "2"]
        if enable_cdcl:
            cmd.append("--spec-cdcl-gate")
    elif draft is not None:
        cmd += ["-md", draft.path, "-ngld", "99",
                "--spec-type", "draft-simple",
                "--spec-draft-n-max", "2", "--spec-draft-n-min", "1"]
        if enable_cdcl:
            cmd.append("--spec-cdcl-gate")
    cmd += profile_args
    return cmd


def free_port_if_llama(port: int) -> None:
    """Terminate any stale llama-server.exe listening on `port` (Windows)."""
    if sys.platform != "win32":
        return
    try:
        out = subprocess.run(["netstat", "-ano"], capture_output=True, text=True, timeout=10)
        pids: set[int] = set()
        needle = f":{port}"
        for line in out.stdout.splitlines():
            if needle in line and "LISTENING" in line:
                parts = line.split()
                if parts and parts[-1].isdigit():
                    pids.add(int(parts[-1]))
        for pid in pids:
            tl = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                capture_output=True, text=True, timeout=10,
            )
            if "llama-server.exe" in tl.stdout.lower():
                print(f"[clean] stopping stale llama-server.exe (PID {pid}) on port {port}")
                subprocess.run(["taskkill", "/F", "/PID", str(pid)],
                               capture_output=True, timeout=10)
                time.sleep(0.5)
    except Exception:  # noqa: BLE001
        pass


def wait_health(port: int, timeout_s: int = 300, proc: subprocess.Popen | None = None) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if json.loads(r.read()).get("status") == "ok":
                    return True
        except OSError:
            pass
        time.sleep(1)
    return False


def smoke_request(port: int, n_predict: int = 64) -> float:
    body = json.dumps({
        "prompt": "Напиши функцию сложения двух чисел на Python с докстрингом.",
        "n_predict": n_predict, "temperature": 0, "seed": 1,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion", data=body,
        headers={"Content-Type": "application/json; charset=utf-8"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["timings"]["predicted_per_second"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="kaskad-run",
        description="One-command launcher for the Kaskad llama-server setup")
    ap.add_argument("--profile", choices=sorted(PROFILES), default="coding")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--mtp", action="store_true",
                    help="enable native MTP speculative decoding (regression on "
                         "this hardware: 7.52 vs 9.91 tok/s; use for "
                         "experimentation only)")
    ap.add_argument("--draft",
                    help="enable speculative draft (only ~x1.06 on this arch, "
                         "see PHASE0_REPORT)")
    ap.add_argument("--ctx", type=int, default=None,
                    help="context size override (default: profile's ctx); "
                         "the tensor split is re-planned automatically")
    ap.add_argument("--kv-quant", choices=["auto", "q8_0", "tbq3_0", "q4_0", "q4_1", "q5_0", "q5_1", "f16"],
                    default="auto", help="KV cache quantization format (default: auto)")
    ap.add_argument("--thinking", "--reasoning", dest="thinking",
                    choices=["auto", "on", "off"], default=None,
                    help="model thinking/reasoning mode (default: profile default)")
    ap.add_argument("--thinking-budget", "--reasoning-budget", dest="thinking_budget",
                    type=int, default=None,
                    help="token budget for model thinking (-1 for unlimited, 0 to disable, N>0)")
    ap.add_argument("--reasoning-format", choices=["none", "deepseek", "deepseek-legacy"],
                    default=None,
                    help="format for returning thought tags (default: deepseek)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--llama-dir", default=DEFAULT_LLAMA_DIR)
    ap.add_argument("--calib", default=str(ROOT / "calib.json"))
    ap.add_argument("--smoke", action="store_true",
                    help="after startup run a greedy test completion and print t/s")
    ap.add_argument("--smoke-exit", action="store_true",
                    help="like --smoke, then stop the server and exit")
    ap.add_argument("--no-cdcl", action="store_true",
                    help="disable Physics-CDCL invariant verification gate on speculative drafts")
    args = ap.parse_args(argv)

    prof = PROFILES[args.profile]
    ctx = args.ctx or prof["ctx"]
    kv_quant = args.kv_quant if args.kv_quant != "auto" else prof.get("kv_quant", "auto")
    reasoning = args.thinking or prof.get("reasoning", "auto")
    reasoning_format = args.reasoning_format or prof.get("reasoning_format", "deepseek")
    reasoning_budget = args.thinking_budget if args.thinking_budget is not None else prof.get("reasoning_budget")
    calib = load_calib(args.calib)
    overheads = load_overheads(OVERHEADS_PATH)
    model = read_model(args.model)
    draft = read_model(args.draft) if args.draft else None
    hw = probe()

    # A benchmark-validated config for this exact model+ctx overrides the
    # conservative plan (the formula over-budgets hybrid KV; measurement wins).
    kg = get_known_good(overheads, model.file_size, ctx) if kv_quant in ("auto", "q8_0", "tbq3_0") else None
    if kg and kg.get("kv_quant") and kv_quant == "auto":
        kv_quant = kg["kv_quant"]
    force_tail = kg.get("n_gpu_tail") if kg else None
    threads_override = kg.get("threads") if kg else None
    mtp_n_max = (kg.get("mtp_n_max") if kg else None) or 2
    enable_mtp = args.mtp and getattr(model, "quant", None) != "PQ2_0"
    if args.mtp and getattr(model, "quant", None) == "PQ2_0":
        print("WARNING: draft-mtp is incompatible with PQ2_0 Hadamard-latent embeddings; skipping MTP")
    plan = make_plan(model, draft, ctx, hw, calib, overheads=overheads,
                     force_tail=force_tail, kv_quant=kv_quant,
                     threads=threads_override, enable_mtp=enable_mtp)

    tag = "measured" if kg else "planned"
    budget_str = f" (budget {reasoning_budget})" if reasoning_budget is not None else ""
    print(f"kaskad-run profile={args.profile}: ctx={plan.ctx}, kv={plan.kv_quant}, "
          f"thinking={reasoning}{budget_str}, "
          f"FFN tail {plan.n_gpu_tail}/{plan.n_layer} blocks on GPU ({tag}), "
          f"threads={plan.threads}, predicted {plan.pred_tps:.2f} t/s")
    if kg and kg.get("tps"):
        print(f"  (validated benchmark: {kg['tps']:.1f} t/s)")
    for w in plan.warnings:
        print(f"WARNING: {w}")

    cmd = build_server_cmd(args.llama_dir, model, plan, prof["sampler"],
                           args.port, draft, n_parallel=prof.get("np", 1),
                           mtp_n_max=mtp_n_max, enable_mtp=args.mtp,
                           reasoning=reasoning,
                           reasoning_format=reasoning_format,
                           reasoning_budget=reasoning_budget,
                           enable_cdcl=not args.no_cdcl)
    if args.mtp and getattr(model, "has_mtp", False) and prof.get("np", 1) == 1:
        cdcl_status = "with Physics-CDCL" if not args.no_cdcl else "without CDCL"
        print(f"native MTP head detected -> draft-mtp (n_max={mtp_n_max}, {cdcl_status}) enabled")
    free_port_if_llama(args.port)
    log_path = ROOT / "configs" / f"server_{args.profile}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"starting llama-server (log: {log_path})")

    creationflags = getattr(subprocess, "HIGH_PRIORITY_CLASS", 0) if sys.platform == "win32" else 0
    for attempt in range(2):
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                    creationflags=creationflags)
            try:
                if wait_health(args.port, proc=proc):
                    try:
                        smoke_request(args.port, n_predict=1)
                    except Exception:  # noqa: BLE001
                        pass
                    print(f"ready: OpenAI-compatible API at http://127.0.0.1:{args.port}/v1")
                    if args.smoke or args.smoke_exit:
                        tps = smoke_request(args.port)
                        print(f"smoke: {tps:.2f} t/s (greedy, 64 tokens)")
                        if args.smoke_exit:
                            proc.terminate()
                            proc.wait(timeout=20)
                            return 0
                    proc.wait()
                    return 0

                crashed = proc.poll() is not None
                if not crashed:
                    proc.terminate()
                if attempt == 0 and crashed:
                    # Self-heal on early startup crash (e.g. VRAM OOM): relax once.
                    if enable_mtp:
                        enable_mtp = False
                        print("WARNING: startup failed with MTP; retrying without MTP")
                    elif plan.kv_quant == "q8_0":
                        plan = make_plan(model, draft, ctx, hw, calib, overheads=overheads,
                                         kv_quant="tbq3_0", threads=threads_override,
                                         enable_mtp=enable_mtp)
                        print("WARNING: startup failed with q8_0 KV; retrying with tbq3_0")
                    elif plan.n_gpu_tail > 0:
                        plan = make_plan(model, draft, ctx, hw, calib, overheads=overheads,
                                         force_tail=plan.n_gpu_tail - 1, kv_quant=plan.kv_quant,
                                         threads=threads_override, enable_mtp=enable_mtp)
                        print(f"WARNING: startup failed; retrying with FFN tail {plan.n_gpu_tail}/{plan.n_layer}")
                    else:
                        break
                    cmd = build_server_cmd(args.llama_dir, model, plan, prof["sampler"],
                                           args.port, draft, n_parallel=prof.get("np", 1),
                                           mtp_n_max=mtp_n_max, enable_mtp=enable_mtp,
                                           reasoning=reasoning,
                                           reasoning_format=reasoning_format,
                                           reasoning_budget=reasoning_budget,
                                           enable_cdcl=not args.no_cdcl)
                    continue

                print("ERROR: health check failed; see log tail:")
                for line in log_path.read_text(encoding="utf-8",
                                               errors="replace").splitlines()[-12:]:
                    print(f"  {line}")
                return 1
            except KeyboardInterrupt:
                print("stopping server...")
                proc.terminate()
                proc.wait(timeout=20)
                return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

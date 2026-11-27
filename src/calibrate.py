"""Phase 0.4 calibration: fit the per-token latency model and emit calib.json.

Model (decode, hybrid split): t_tok_ms = cpu_bytes/BW_ram + gpu_bytes/BW_vram + c0
Fitted by least squares over B1 + B3 + B4 points (medians of 3 runs each).
B2 (naive layer offload) is predicted with the same constants as a holdout check.
Speculative cycle (B5) is calibrated as t_round = alpha * drafted + beta.

All raw data lives in bench/results/*; medians are restated here explicitly
to keep the calibration auditable.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "calib.json"

GiB = 1e9  # decimal GB used throughout (bandwidths in GB/s)

# --- tensor byte accounting (from bench/models.json, inventory.py) ---------
TOTAL = 12_347_734_016
TOKEN_EMBD = 546_304_000          # looked up per token, not streamed -> excluded
OUTPUT = 1_042_964_480            # output head, read every token
FFN_PER_BLOCK = 114_892_800       # ffn_up/gate/down per block, uniform
N_LAYER = 64
PER_LAYER = (TOTAL - TOKEN_EMBD - OUTPUT) / N_LAYER  # full repeating layer

RESIDENT = TOTAL - TOKEN_EMBD     # bytes read per decoded token (worst case)


def split_bytes(n_gpu_tail_blocks: int):
    """Hybrid split: attn/norm/other of all layers + output + N tail FFN on GPU."""
    cpu = FFN_PER_BLOCK * (N_LAYER - n_gpu_tail_blocks)
    gpu = RESIDENT - cpu
    return cpu, gpu


# --- measured decode points (median ms/token of 3 runs) --------------------
# label, cpu_bytes, gpu_bytes, measured t/s
POINTS_FIT = []
# B1 CPU-only, t=20 (llama-bench tg64): whole resident set on CPU
POINTS_FIT.append(("B1 cpu-only", RESIDENT, 0, 3.956))
# B3 split N=0 (ctx 8192): all FFN matrices on CPU
cpu, gpu = split_bytes(0)
POINTS_FIT.append(("B3 split N=0", cpu, gpu, 4.66))
for n, tps in ((8, 4.90), (14, 6.28), (16, 6.56), (18, 6.86)):
    cpu, gpu = split_bytes(n)
    POINTS_FIT.append((f"B4 split N={n}", cpu, gpu, tps))

# B2 naive layer offload (holdout): k full layers on GPU, output stays on CPU
POINTS_HOLDOUT = []
for k, tps in ((12, 3.451), (18, 3.787), (24, 4.152)):
    gpu = PER_LAYER * k
    cpu = RESIDENT - gpu
    POINTS_HOLDOUT.append((f"B2 naive ngl={k}", cpu, gpu, tps))


def fit():
    a = np.array([[p[1] / GiB, p[2] / GiB, 1.0] for p in POINTS_FIT])
    y = np.array([1000.0 / p[3] for p in POINTS_FIT])  # ms per token
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    inv_bw_ram, inv_bw_vram, c0 = coef
    return {
        "BW_ram_eff_GBs": 1000.0 / inv_bw_ram if inv_bw_ram > 0 else None,
        "BW_vram_eff_GBs": 1000.0 / inv_bw_vram if inv_bw_vram > 0 else None,
        "c0_ms": c0,
        "_coef": coef,
    }


def report(coef):
    rows = []
    for label, cpu, gpu, tps in POINTS_FIT + POINTS_HOLDOUT:
        pred_ms = coef @ np.array([cpu / GiB, gpu / GiB, 1.0])
        pred_tps = 1000.0 / pred_ms
        err = (pred_tps - tps) / tps * 100
        rows.append((label, tps, pred_tps, err))
    return rows


# --- speculative cycle (B5, server stack, target split N=14, ctx 4096) -----
# n_max -> (median t/s, drafted, accepted) over 256 predicted tokens, greedy
SPEC = {
    2: (6.62, 186, 161),
    4: (5.58, 288, 182),
    6: (4.89, 393, 188),
    8: (4.26, 508, 190),
    12: (3.63, 723, 192),
}
SPEC_BASE_TPS = 6.25  # same config (N=14, ctx 4096, server) without speculation
N_PRED = 256


def spec_table():
    rows = []
    for n_max, (tps, drafted, accepted) in sorted(SPEC.items()):
        rounds = N_PRED - accepted          # each round commits accepted+1 tokens
        t_round = (N_PRED / tps * 1000) / rounds
        rows.append({
            "n_max": n_max,
            "tps": tps,
            "speedup_vs_base": round(tps / SPEC_BASE_TPS, 3),
            "acceptance_rate": round(accepted / drafted, 3),
            "avg_accepted_run": round(accepted / rounds, 3),
            "drafted_per_round": round(drafted / rounds, 3),
            "t_round_ms": round(t_round, 1),
        })
    return rows


def spec_fit(rows):
    a = np.array([[r["drafted_per_round"], 1.0] for r in rows])
    y = np.array([r["t_round_ms"] for r in rows])
    (alpha, beta), *_ = np.linalg.lstsq(a, y, rcond=None)
    return alpha, beta


def main():
    fitres = fit()
    coef = fitres.pop("_coef")
    rows = report(coef)

    print("=== decode model fit ===")
    print(f"BW_ram_eff  = {fitres['BW_ram_eff_GBs']:.1f} GB/s")
    print(f"BW_vram_eff = {fitres['BW_vram_eff_GBs']:.1f} GB/s")
    print(f"c0          = {fitres['c0_ms']:.1f} ms")
    print()
    max_err_fit = 0.0
    for label, tps, pred, err in rows:
        kind = "fit    " if not label.startswith("B2") else "holdout"
        if not label.startswith("B2"):
            max_err_fit = max(max_err_fit, abs(err))
        print(f"{kind} {label:<18} fact {tps:5.2f} t/s  pred {pred:5.2f} t/s  err {err:+5.1f}%")
    print(f"\nmax |err| over fit points: {max_err_fit:.1f}%")

    # Naive layer-offload runs systematically slower than the hybrid model
    # predicts (per-layer activation ping-pong). Fit a single extra constant.
    naive = [(l, t, p) for l, t, p, _ in rows if l.startswith("B2")]
    extra = float(np.mean([1000.0 / t - 1000.0 / p for _, t, p in naive]))
    naive_corr = []
    for l, t, p in naive:
        pred_tps = 1000.0 / (1000.0 / p + extra)
        err = (pred_tps - t) / t * 100
        naive_corr.append({"label": l, "fact_tps": t, "pred_tps": round(pred_tps, 3), "err_pct": round(err, 1)})
        print(f"naive+c0_extra {l:<18} pred {pred_tps:5.2f} t/s  err {err:+5.1f}%")
    print(f"c0_naive_extra = {extra:.1f} ms")

    srows = spec_table()
    alpha, beta = spec_fit(srows)
    print("\n=== speculative cycle (B5) ===")
    for r in srows:
        print(f"n_max={r['n_max']:<3} {r['tps']:.2f} t/s  x{r['speedup_vs_base']:.2f}  "
              f"acc {r['acceptance_rate']*100:.0f}%  run {r['avg_accepted_run']:.2f}  "
              f"t_round {r['t_round_ms']:.0f} ms")
    print(f"t_round ~= {alpha:.1f} ms/draft-token + {beta:.1f} ms")

    calib = {
        "generated": "phase 0.4, 2026-06-11",
        "hardware": "RTX 4060 Laptop 8GB + i7-13650HX + 2x12GB DDR5-5600, Windows, llama.cpp b9590 cu12",
        "model_decode": {
            "formula": "t_tok_ms = cpu_bytes_GB / BW_ram_eff * 1000 + gpu_bytes_GB / BW_vram_eff * 1000 + c0_ms",
            "BW_ram_eff_GBs": round(fitres["BW_ram_eff_GBs"], 2),
            "BW_vram_eff_GBs": round(fitres["BW_vram_eff_GBs"], 2),
            "c0_ms": round(fitres["c0_ms"], 2),
            "fit_points": [
                {"label": l, "fact_tps": t, "pred_tps": round(p, 3), "err_pct": round(e, 1)}
                for l, t, p, e in rows
            ],
            "notes": [
                "token_embd excluded from resident bytes (row lookup only)",
                "B2 naive points are holdout: same constants, different execution pattern",
                "naive layer offload needs extra constant c0_naive_extra_ms on top of the model",
            ],
            "c0_naive_extra_ms": round(extra, 2),
            "naive_corrected": naive_corr,
        },
        "prefill": {
            "cpu_only_t20_tps": 11.19,
            "naive_ngl24_pp512_tps": 275.1,
            "split_N14_ctx8192_pp22_tps": 18.6,
            "note": "long-prompt prefill is GPU-stream bound (B2); short 22-token prompts amortize poorly",
        },
        "threads_opt": 20,
        "vram_budget": {
            "comment": "all values in MiB (2^20); weights converted from bytes accordingly",
            "resident_weights_gpu_N0_mib": 4242,
            "ffn_block_mib": 109.57,
            "kv_plus_compute_ctx4096_mib": 941,
            "kv_plus_compute_ctx8192_mib": 1064,
            "draft_full_vram_extra_mib": 1190,
            "runtime_pool_reserve_mib": 900,
            "observed_oom": {
                "N=20 ctx8192": "runtime VMM pool grow OOM at first token (headroom 663 MiB)",
                "N=23 ctx8192": "load-time OOM (573 MiB compute buffer)",
                "N=16 + draft ctx4096": "load-time OOM (77 MiB rs cache)",
            },
            "stable_headroom": {"N=18 ctx8192": 910},
            "max_stable": {"no_draft_ctx8192": 18, "with_draft_ctx4096": 14},
        },
        "speculative": {
            "stack": "llama-server --spec-type draft-simple, recurrent draft uses checkpoints",
            "base_tps_same_config": SPEC_BASE_TPS,
            "optimal_n_max": 2,
            "points": srows,
            "t_round_ms_model": {"alpha_per_draft_token": round(alpha, 2), "beta_const": round(beta, 2)},
            "note": "qwen35 draft is recurrent: per-draft-token checkpointing makes drafting expensive; "
                    "speedup only x1.06 at n_max=2 despite 87% acceptance",
        },
        "best_known_configs": {
            "max_decode": {
                "tps": 6.86,
                "cmd": "llama-completion -ngl 99 -ot 'blk\\.([0-9]|[1-3][0-9]|4[0-5])\\.ffn_(up|gate|down)=CPU' "
                       "-fa on -c 8192 -ctk q8_0 -ctv q8_0 -t 20",
            },
            "with_speculative": {
                "tps": 6.62,
                "cmd": "llama-server --spec-type draft-simple --spec-draft-n-max 2 --spec-draft-n-min 1 "
                       "-ngl 99 -ngld 99 -ot 'blk\\.([0-9]|[1-3][0-9]|4[0-9])\\.ffn_(up|gate|down)=CPU' "
                       "-fa on -c 4096 -ctk q8_0 -ctv q8_0 -t 20",
            },
        },
    }
    OUT.write_text(json.dumps(calib, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()

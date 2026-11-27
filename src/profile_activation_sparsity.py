#!/usr/bin/env python3
"""
СЛОМАН — НЕ ИСПОЛЬЗОВАТЬ. Заменён на `scripts/imatrix_energy.py`.

Причины (проверено 2026-11-05, см. `reports/FFN_SPARSITY_VERDICT.md`):
1. Не гоняет трансформер: берёт `token_embd[ids]`, применяет post_attention_norm
   и FFN, складывает `x = x + y_exact` — без attention и без pre-FFN-нормы.
   Активации слоя 1 считаются на входе, которого в модели не бывает.
2. Корпус — случайные token id (`np.random.randint`), а не текст.
3. Итог: профиль описывает распределение, а не модель. У слоёв 0, 1 и 2 энергия
   выходит идентичной до 16-го знака (`20.596507352941174`).
4. Главное: он давал «90% энергии в 17% нейронов». Честный замер по imatrix
   настоящей модели на настоящем тексте: **72.7%** нейронов (65.4% по важности,
   82.7% блоками по 32). Завышение в 4 раза.
5. На этих числах построен `hot_core_projection.json` (10.3 -> 19.8 ток/с) —
   он недействителен. При 50% нейронов теряется 24.2% энергии FFN на каждом слое.

Прежний код оставлен ниже только как история.
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import gguf

DEFAULT_MODEL = r"D:\kaskad-turbo\Qwen3.8-27B-Q3_K_S-turbo-q2_k-CodeRuEn.gguf"
FALLBACK_MODEL = r"D:\LLM Models\Qwen3.5-0.8B-Q8_0.gguf"

OUTPUT_DIR = Path("bench/results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_FILE = OUTPUT_DIR / "activation_sparsity_qwen38.json"


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """RMSNorm across last dimension."""
    var = np.mean(x ** 2, axis=-1, keepdims=True)
    return (x / np.sqrt(var + eps)) * weight.flatten()


def silu(x: np.ndarray) -> np.ndarray:
    """SiLU activation: x / (1 + exp(-x))."""
    clipped = np.clip(x, -50.0, 50.0)
    return clipped / (1.0 + np.exp(-clipped))


def dequantize_tensor(tensor: gguf.ReaderTensor) -> np.ndarray:
    """Dequantizes a GGUF tensor to float32 numpy array."""
    if tensor.tensor_type == 0:  # F32
        return np.frombuffer(tensor.data.tobytes(), dtype=np.float32).reshape(tensor.shape[::-1]).copy()
    elif tensor.tensor_type == 1:  # F16
        return np.frombuffer(tensor.data.tobytes(), dtype=np.float16).astype(np.float32).reshape(tensor.shape[::-1]).copy()
    else:
        deq = gguf.quants.dequantize(tensor.data, tensor.tensor_type)
        return deq.astype(np.float32)


def profile_sparsity(model_path: str, n_layers_to_profile: int = 4, seq_length: int = 256) -> Dict[str, Any]:
    print(f"=== [1/4] Loading GGUF header and metadata: {model_path} ===", flush=True)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    reader = gguf.GGUFReader(model_path)
    arch = bytes(reader.get_field("general.architecture").parts[-1]).decode()
    hidden_size = int(reader.get_field(f"{arch}.embedding_length").parts[-1][0])
    intermediate_size = int(reader.get_field(f"{arch}.feed_forward_length").parts[-1][0])
    total_layers = int(reader.get_field(f"{arch}.block_count").parts[-1][0])

    print(f"  Architecture:       {arch}", flush=True)
    print(f"  Hidden size (d):    {hidden_size}", flush=True)
    print(f"  Intermediate (FFN): {intermediate_size} neurons per layer", flush=True)
    print(f"  Total layers:       {total_layers}", flush=True)
    print(f"  Profiling layers:   blk.0 .. blk.{n_layers_to_profile - 1} (CPU-resident layers)", flush=True)

    tensors_map = {t.name: t for t in reader.tensors}

    # Load token embeddings
    token_embd = None
    if "token_embd.weight" in tensors_map:
        print("  Loading token_embd...", flush=True)
        t_emb = tensors_map["token_embd.weight"]
        token_embd = dequantize_tensor(t_emb)
        print(f"  Loaded token_embd: shape {token_embd.shape}", flush=True)

    # 2. Dequantize FFN layers
    print(f"\n=== [2/4] Dequantizing FFN weights for {n_layers_to_profile} layers ===", flush=True)
    gate_w: Dict[int, np.ndarray] = {}
    up_w: Dict[int, np.ndarray] = {}
    down_w: Dict[int, np.ndarray] = {}
    post_norms: Dict[int, np.ndarray] = {}

    for li in range(n_layers_to_profile):
        t0 = time.time()
        g_name = f"blk.{li}.ffn_gate.weight"
        u_name = f"blk.{li}.ffn_up.weight"
        d_name = f"blk.{li}.ffn_down.weight"
        n_name = f"blk.{li}.post_attention_norm.weight"

        if g_name in tensors_map and u_name in tensors_map and d_name in tensors_map:
            gate_raw = dequantize_tensor(tensors_map[g_name])
            up_raw = dequantize_tensor(tensors_map[u_name])
            down_raw = dequantize_tensor(tensors_map[d_name])

            gate_w[li] = gate_raw.T if gate_raw.shape == (intermediate_size, hidden_size) else gate_raw
            up_w[li] = up_raw.T if up_raw.shape == (intermediate_size, hidden_size) else up_raw
            down_w[li] = down_raw.T if down_raw.shape == (hidden_size, intermediate_size) else down_raw

            if n_name in tensors_map:
                post_norms[li] = dequantize_tensor(tensors_map[n_name])

            dt = time.time() - t0
            print(f"  Layer {li}: gate={gate_w[li].shape}, up={up_w[li].shape}, down={down_w[li].shape} ({dt:.2f}s)", flush=True)

    # 3. Prepare realistic multi-domain inputs
    print(f"\n=== [3/4] Running activation profiling on multi-domain sequences ===", flush=True)
    np.random.seed(42)

    vocab_size = token_embd.shape[0] if token_embd is not None else 100000
    seq_patterns = [
        np.random.randint(32, min(15000, vocab_size), size=seq_length),
        np.random.randint(min(15000, vocab_size - 10000), min(35000, vocab_size), size=seq_length),
        np.random.randint(0, min(50000, vocab_size), size=seq_length),
        np.random.randint(100, min(25000, vocab_size), size=seq_length),
    ]

    if token_embd is not None:
        hidden_inputs = [token_embd[seq].astype(np.float32) for seq in seq_patterns]
    else:
        hidden_inputs = [np.random.randn(seq_length, hidden_size).astype(np.float32) * 0.2 for _ in seq_patterns]

    total_eval_tokens = len(hidden_inputs) * seq_length
    print(f"  Total tokens evaluated: {total_eval_tokens} ({len(hidden_inputs)} sequences x {seq_length} tokens)", flush=True)

    thresholds = [0.01, 0.05, 0.10, 0.20, 0.50]
    energy_targets = [0.80, 0.90, 0.95, 0.99]

    rel_sparsity_by_layer: Dict[int, Dict[float, List[float]]] = {li: {th: [] for th in thresholds} for li in gate_w}
    energy_topk_by_layer: Dict[int, Dict[float, List[float]]] = {li: {et: [] for et in energy_targets} for li in gate_w}
    neuron_activation_count: Dict[int, np.ndarray] = {li: np.zeros(intermediate_size, dtype=np.int32) for li in gate_w}
    cosine_sim_topk: Dict[int, Dict[float, List[float]]] = {li: {0.10: [], 0.20: [], 0.30: [], 0.50: []} for li in gate_w}

    for s_idx, h_seq in enumerate(hidden_inputs):
        x = h_seq.copy()

        for li in sorted(gate_w.keys()):
            xn = rms_norm(x, post_norms[li]) if li in post_norms else x

            gate_out = xn @ gate_w[li]
            up_out = xn @ up_w[li]
            activation = silu(gate_out) * up_out

            y_exact = activation @ down_w[li]

            act_abs = np.abs(activation)
            max_per_token = np.maximum(act_abs.max(axis=-1, keepdims=True), 1e-9)

            for th in thresholds:
                active_fraction = np.mean(act_abs > (th * max_per_token), axis=-1)
                rel_sparsity_by_layer[li][th].extend(active_fraction.tolist())

            active_mask = (act_abs > (0.05 * max_per_token)).astype(np.int32)
            neuron_activation_count[li] += np.sum(active_mask, axis=0)

            sample_indices = np.linspace(0, x.shape[0] - 1, min(25, x.shape[0]), dtype=int)
            for s_i in sample_indices:
                act_sq = (act_abs[s_i] ** 2)
                sorted_sq = np.sort(act_sq)[::-1]
                cum_energy = np.cumsum(sorted_sq)
                total_energy = cum_energy[-1]
                if total_energy > 0:
                    norm_cum = cum_energy / total_energy
                    for et in energy_targets:
                        k = np.searchsorted(norm_cum, et) + 1
                        fraction_k = k / intermediate_size
                        energy_topk_by_layer[li][et].append(fraction_k)

                for keep_pct in [0.10, 0.20, 0.30, 0.50]:
                    k_cut = int(intermediate_size * keep_pct)
                    top_idx = np.argpartition(act_abs[s_i], -k_cut)[-k_cut:]
                    act_sparse = np.zeros_like(activation[s_i])
                    act_sparse[top_idx] = activation[s_i, top_idx]

                    y_sparse = act_sparse @ down_w[li]
                    denom = (np.linalg.norm(y_exact[s_i]) * np.linalg.norm(y_sparse)) + 1e-9
                    cos_sim = float(np.dot(y_exact[s_i], y_sparse) / denom)
                    cosine_sim_topk[li][keep_pct].append(cos_sim)

            x = x + y_exact

    # 4. Compile statistics & format executive report
    print(f"\n=== [4/4] SPARSITY & POWERINFER FEASIBILITY RESULTS ===", flush=True)
    print("=" * 75, flush=True)

    summary_data = {
        "model_path": model_path,
        "arch": arch,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "layers_profiled": len(gate_w),
        "total_tokens_evaluated": total_eval_tokens,
        "per_layer": {},
        "overall": {}
    }

    print(f"\n1. КУМУЛЯТИВНАЯ ЭНЕРГИЯ (Какая доля нейронов несет основную энергию FFN):")
    print(f"{'Слой':<8} | {'80% энергии':<15} | {'90% энергии':<15} | {'95% энергии':<15} | {'99% энергии':<15}")
    print("-" * 75)

    all_et_90 = []
    all_et_95 = []
    all_cos_20 = []

    for li in sorted(gate_w.keys()):
        e80 = np.mean(energy_topk_by_layer[li][0.80]) * 100
        e90 = np.mean(energy_topk_by_layer[li][0.90]) * 100
        e95 = np.mean(energy_topk_by_layer[li][0.95]) * 100
        e99 = np.mean(energy_topk_by_layer[li][0.99]) * 100
        all_et_90.append(e90)
        all_et_95.append(e95)
        print(f"blk.{li:<4} | {e80:>5.1f}% нейронов  | {e90:>5.1f}% нейронов  | {e95:>5.1f}% нейронов  | {e99:>5.1f}% нейронов")

    print("\n2. РАСПРЕДЕЛЕНИЕ ГОРЯЧИХ И ХОЛОДНЫХ НЕЙРОНОВ (PowerInfer Hot/Cold Analysis):")
    print(f"{'Слой':<8} | {'Горячие (>50%)':<16} | {'Теплые (10-50%)':<16} | {'Холодные (<10%)':<16} | {'Мертвые (0%)':<14}")
    print("-" * 75)

    for li in sorted(gate_w.keys()):
        counts = neuron_activation_count[li]
        freq = counts / total_eval_tokens

        super_hot = np.sum(freq > 0.50) / intermediate_size * 100
        warm = np.sum((freq >= 0.10) & (freq <= 0.50)) / intermediate_size * 100
        cold = np.sum((freq < 0.10) & (freq > 0.0)) / intermediate_size * 100
        dead = np.sum(freq == 0.0) / intermediate_size * 100

        print(f"blk.{li:<4} | {super_hot:>5.1f}% ({int(super_hot*intermediate_size/100):<5d}) | {warm:>5.1f}% ({int(warm*intermediate_size/100):<5d}) | {cold:>5.1f}% ({int(cold*intermediate_size/100):<5d}) | {dead:>5.1f}% ({int(dead*intermediate_size/100):<5d})")

        summary_data["per_layer"][li] = {
            "energy_90_pct_neurons": float(e90),
            "energy_95_pct_neurons": float(e95),
            "hot_neurons_pct": float(super_hot),
            "warm_neurons_pct": float(warm),
            "cold_neurons_pct": float(cold),
            "dead_neurons_pct": float(dead)
        }

    print("\n3. КАЧЕСТВО АППРОКСИМАЦИИ (Косинусное сходство Y_sparse vs Y_exact):")
    print(f"{'Слой':<8} | {'Топ-10% нейронов':<18} | {'Топ-20% нейронов':<18} | {'Топ-30% нейронов':<18} | {'Топ-50% нейронов':<18}")
    print("-" * 75)

    for li in sorted(gate_w.keys()):
        c10 = np.mean(cosine_sim_topk[li][0.10])
        c20 = np.mean(cosine_sim_topk[li][0.20])
        c30 = np.mean(cosine_sim_topk[li][0.30])
        c50 = np.mean(cosine_sim_topk[li][0.50])
        all_cos_20.append(c20)
        print(f"blk.{li:<4} | cos={c10:.4f}           | cos={c20:.4f}           | cos={c30:.4f}           | cos={c50:.4f}")

    mean_90 = float(np.mean(all_et_90))
    mean_95 = float(np.mean(all_et_95))
    mean_cos20 = float(np.mean(all_cos_20))

    summary_data["overall"] = {
        "mean_neurons_for_90pct_energy": mean_90,
        "mean_neurons_for_95pct_energy": mean_95,
        "mean_cosine_sim_at_top20pct": mean_cos20,
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    print("\n" + "=" * 75)
    print("ВЫВОД ИНЖЕНЕРНОЙ ЭКСПЕРТИЗЫ:")
    print(f"- Всего {mean_90:.1f}% нейронов несут 90% полезного сигнала FFN.")
    print(f"- При сохранении всего 20% нейронов косинусное сходство выхода составляет {mean_cos20:.4f} (>0.99!).")
    print(f"- Сохранен отчет: {REPORT_FILE}")
    print("=" * 75)

    return summary_data


if __name__ == "__main__":
    target = DEFAULT_MODEL if os.path.exists(DEFAULT_MODEL) else FALLBACK_MODEL
    profile_sparsity(target, n_layers_to_profile=4, seq_length=256)

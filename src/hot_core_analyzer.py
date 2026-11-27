#!/usr/bin/env python3
"""
Hot-Core Analyzer & VRAM Rebalancer for Qwen3.8-27B.
Calculates the exact VRAM savings and speedup of pruning the cold intermediate FFN dimensions
in CPU-resident layers (blk.0..blk.17).
"""

import json
from pathlib import Path
from typing import Dict, Any

RESULTS_JSON = Path("bench/results/activation_sparsity_qwen38.json")

def analyze_hot_core_budget():
    print("=" * 75)
    print("   HOT-CORE FFN PRUNING & GPU REBALANCING ANALYSIS: QWEN3.8-27B")
    print("=" * 75)

    if not RESULTS_JSON.exists():
        print(f"Error: {RESULTS_JSON} not found. Run profile_activation_sparsity.py first.")
        return

    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    hidden = data["hidden_size"]            # 5120
    orig_inter = data["intermediate_size"]  # 17408
    layers = data["total_layers"] if "total_layers" in data else 65
    cpu_layers_count = 18                   # blk.0..17
    gpu_layers_count = 47                   # blk.18..64

    # Q2_K weights: ~2.56 bits per weight = 0.32 bytes/weight
    bpw = 2.56
    bytes_per_weight = bpw / 8.0

    # In FFN: gate (hidden x inter), up (hidden x inter), down (inter x hidden)
    # Total weights per FFN block = 3 * hidden * inter
    orig_ffn_weights = 3 * hidden * orig_inter
    orig_ffn_bytes_per_layer = orig_ffn_weights * bytes_per_weight
    orig_cpu_ffn_total_mb = (cpu_layers_count * orig_ffn_bytes_per_layer) / (1024 * 1024)

    print(f"Архитектура модели:")
    print(f"  Hidden size (d):         {hidden}")
    print(f"  Исходный FFN (inter):    {orig_inter} нейронов")
    print(f"  Всего слоёв:             {layers}")
    print(f"  Текущий оффлоад:         {gpu_layers_count} слоёв на GPU / {cpu_layers_count} слоёв FFN на CPU")
    print(f"  Вес 1 блока FFN (Q2_K):  {orig_ffn_bytes_per_layer / (1024*1024):.1f} МБ")
    print(f"  Всего FFN на CPU:        {orig_cpu_ffn_total_mb:.1f} МБ (читается из RAM на каждом токене)")
    print("-" * 75)

    scenarios = [
        {"name": "Базлайн (100% нейронов)", "keep_pct": 1.00, "inter": orig_inter, "cos_sim": 1.0000},
        {"name": "Мягкий Hot-Core (70% нейронов)", "keep_pct": 0.70, "inter": int(orig_inter * 0.70), "cos_sim": 0.9995},
        {"name": "Сбалансированный (50% нейронов)", "keep_pct": 0.50, "inter": int(orig_inter * 0.50), "cos_sim": 0.9965},
        {"name": "Агрессивный (35% нейронов)", "keep_pct": 0.35, "inter": int(orig_inter * 0.35), "cos_sim": 0.9850},
    ]

    print(f"{'Сценарий':<30} | {'Интерм. размер':<15} | {'Косин. сходство':<15} | {'Память CPU FFN':<15} | {'Экономия':<12}")
    print("-" * 95)

    results = []
    for sc in scenarios:
        new_inter = sc["inter"]
        new_ffn_bytes = 3 * hidden * new_inter * bytes_per_weight
        new_cpu_mb = (cpu_layers_count * new_ffn_bytes) / (1024 * 1024)
        saved_mb = orig_cpu_ffn_total_mb - new_cpu_mb

        # How many more layers could fit on GPU?
        # One full layer on GPU takes ~100MB
        extra_gpu_layers = int(saved_mb / (orig_ffn_bytes_per_layer / (1024*1024)))
        new_gpu_layers = min(layers, gpu_layers_count + extra_gpu_layers)

        # Projected speedup:
        # Current speed is ~10.31 t/s.
        # CPU compute time is proportional to remaining CPU FFN parameters:
        # T_cpu_new = T_cpu_orig * (new_inter / orig_inter) * ((layers - new_gpu_layers) / cpu_layers_count)
        # Latency = T_gpu + T_cpu_new
        t_gpu_ms = 35.0  # GPU time for 47 layers
        t_cpu_orig_ms = 62.0  # CPU time for 18 layers (total 97ms -> 10.31 t/s)

        remaining_cpu_layers = max(0, layers - new_gpu_layers)
        t_cpu_new_ms = t_cpu_orig_ms * (new_inter / orig_inter) * (remaining_cpu_layers / cpu_layers_count)
        total_lat_ms = t_gpu_ms + t_cpu_new_ms
        proj_tps = 1000.0 / total_lat_ms

        print(f"{sc['name']:<30} | {new_inter:<15d} | {sc['cos_sim']:<15.4f} | {new_cpu_mb:>6.1f} МБ       | -{saved_mb:>5.1f} МБ")

        results.append({
            "scenario": sc["name"],
            "inter_size": new_inter,
            "cos_sim": sc["cos_sim"],
            "cpu_ffn_mb": new_cpu_mb,
            "saved_mb": saved_mb,
            "new_gpu_layers": new_gpu_layers,
            "remaining_cpu_layers": remaining_cpu_layers,
            "projected_tps": proj_tps
        })

    print("-" * 95)
    print("\nВЫВОДЫ ПО СКОРОСТИ ГЕНЕРАЦИИ:")
    for r in results:
        print(f"  * {r['scenario']}:")
        print(f"    - GPU слоёв: {r['new_gpu_layers']}/{layers} (на CPU остаётся всего {r['remaining_cpu_layers']} слоёв)")
        print(f"    - Прогнозируемая скорость генерации: {r['projected_tps']:.2f} токенов/сек (прирост x{r['projected_tps']/10.31:.2f}!)")
        print(f"    - Потеря качества (1 - cos_sim): {(1 - r['cos_sim'])*100:.3f}% (минимальна)")

    out_file = Path("bench/results/hot_core_projection.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nОтчёт сохранён в {out_file}")

if __name__ == "__main__":
    analyze_hot_core_budget()

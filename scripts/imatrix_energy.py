#!/usr/bin/env python3
"""imatrix_energy.py — честная энергия нейронов FFN, снятая с настоящей модели.

ЧТО НЕ ТАК С ПРЕДЫДУЩИМ ПРОФАЙЛЕРОМ (`src/profile_activation_sparsity.py`).
Он давал числа, на которых уже построен вывод «50% нейронов хватает»:

1. **Не гонял трансформер.** Брал `token_embd[random_ids]`, применял post_attention_norm
   и FFN, складывал `x = x + y_exact` — без attention, без pre-FFN-нормы. То есть
   активации слоя 1 считались на входе, которого в модели не бывает.
2. **Корпус — случайные token id** (`np.random.randint`), не текст.
3. В результате профиль описывал распределение, а не модель: у слоёв 0, 1 и 2
   энергия выходила **идентичной до 16-го знака** (`20.596507352941174`), что для
   настоящих слоёв невозможно.

ОТКУДА БЕРЁТСЯ ЧЕСТНАЯ ЭНЕРГИЯ. `llama-imatrix` прогоняет настоящую модель по
настоящему тексту и по каждому тензору копит `in_sum2` — сумму квадратов входа по
столбцам. Для `ffn_down` вход — это выход SwiGLU, то есть столбцы ровно
соответствуют нейронам FFN. Значит `blk.N.ffn_down.weight.in_sum2[j]` делить на
число токенов = средняя квадратичная активация нейрона j на реальном корпусе.

ВАЖНАЯ ПОПРАВКА, КОТОРОЙ НЕТ В СТАРОЙ МЕТРИКЕ. Энергия активации — не вклад в выход.
Вклад нейрона j в `y = W_down · act` равен `act_j² · ||W_down[:,j]||²`. Нейрон с
большой активацией и почти нулевым столбцом в выходе не участвует. Поэтому основной
рейтинг здесь — `importance = mean(act_j²) * ||W_down[:,j]||²`, а чистая энергия
приводится рядом для сравнения.

  python scripts/imatrix_energy.py                    # все слои по энергии + 8 по важности
  python scripts/imatrix_energy.py --norm-layers 16   # сколько слоёв считать по важности
  python scripts/imatrix_energy.py --json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import gguf
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
IMATRIX = Path(r"D:\kaskad-turbo\Qwen3.8-27B-Q3_K_S.imatrix")
MODEL = Path(r"D:\kaskad-turbo\Qwen3.8-27B-Q3_K_S-turbo-q2_k.gguf")
OUT = ROOT / "bench" / "results" / "ffn_neuron_energy.json"

BLOCK_ALIGN = 32          # выравнивание под кэш-линию / структурную разреженность
TARGETS = (0.80, 0.90, 0.95, 0.99)


def load_imatrix() -> tuple[dict[int, np.ndarray], int]:
    """Возвращает {layer: energy_per_neuron} и число токенов калибровки."""
    r = gguf.GGUFReader(str(IMATRIX))
    energy: dict[int, np.ndarray] = {}
    counts: set[int] = set()
    for t in r.tensors:
        if not t.name.endswith("ffn_down.weight.in_sum2"):
            continue
        layer = int(t.name.split(".")[1])
        vals = np.frombuffer(t.data.tobytes(), dtype=np.float32).astype(np.float64)
        energy[layer] = np.maximum(vals, 0.0)
        cname = t.name.replace("in_sum2", "counts")
        for t2 in r.tensors:
            if t2.name == cname:
                counts.add(int(np.frombuffer(t2.data.tobytes(), dtype=np.float32)[0]))
                break
    n_tok = max(counts) if counts else 0
    return energy, n_tok


def down_col_norms(model_path: Path, layer: int, n_neurons: int) -> np.ndarray | None:
    """Нормы столбцов W_down по нейронам: ||W_down[:, j]|| для j в 0..n_neurons-1."""
    r = gguf.GGUFReader(str(model_path))
    name = f"blk.{layer}.ffn_down.weight"
    t = next((x for x in r.tensors if x.name == name), None)
    if t is None:
        return None
    w = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)
    # ориентация: ось длины n_neurons и есть ось нейронов (вход down_proj)
    if w.shape[0] == n_neurons:
        norms = np.linalg.norm(w, axis=1)      # нейрон = строка
    elif w.shape[1] == n_neurons:
        norms = np.linalg.norm(w, axis=0)      # нейрон = столбец
    else:
        raise ValueError(f"{name}: форма {w.shape} не совпала с n_neurons={n_neurons}")
    del w
    return norms.astype(np.float64)


def curve(weights: np.ndarray, targets=TARGETS) -> dict:
    """Доля нейронов, нужная для заданной доли энергии; и в блоках по 32."""
    total = weights.sum()
    if total <= 0:
        return {}
    order = np.argsort(-weights)
    cum = np.cumsum(weights[order]) / total
    out = {"total": float(total), "n": int(weights.size),
           "dead": int(np.sum(weights <= 0))}
    for t in targets:
        k = int(np.searchsorted(cum, t) + 1)
        out[f"frac_neurons_for_{int(t * 100)}"] = k / weights.size
    # блочная гранулярность: энергия целыми блоками по BLOCK_ALIGN, отсортированными по сумме
    nb = weights.size // BLOCK_ALIGN
    blocks = weights[: nb * BLOCK_ALIGN].reshape(nb, BLOCK_ALIGN).sum(axis=1)
    border = np.argsort(-blocks)
    bcum = np.cumsum(blocks[border]) / total
    for t in targets:
        kb = int(np.searchsorted(bcum, t) + 1)
        out[f"frac_blocks32_for_{int(t * 100)}"] = kb / nb
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--norm-layers", type=int, default=8,
                    help="сколько слоёв считать по важности (требует де-кванта, медленно)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if not IMATRIX.exists():
        raise SystemExit(f"нет imatrix: {IMATRIX}")
    energy, n_tok = load_imatrix()
    layers = sorted(energy)
    print(f"imatrix: {len(layers)} слоёв, калибровка {n_tok} токенов\n")

    per_layer_energy = {li: curve(energy[li]) for li in layers}

    # --- важность = энергия * ||столбец W_down||^2, на подмножестве слоёв ---
    stride = max(1, len(layers) // max(1, args.norm_layers))
    norm_layers = layers[::stride][: args.norm_layers]
    per_layer_importance: dict[int, dict] = {}
    if MODEL.exists():
        print(f"считаю важность (энергия x норма столбца) по слоям {norm_layers} ...")
        for li in norm_layers:
            nrn = energy[li].size
            try:
                nr = down_col_norms(MODEL, li, nrn)
            except Exception as e:                     # noqa: BLE001
                print(f"  blk.{li}: {e}")
                continue
            if nr is None:
                continue
            imp = energy[li] * (nr ** 2)
            per_layer_importance[li] = curve(imp)
            print(f"  blk.{li}: норма столбцов посчитана")
    else:
        print(f"модели нет по пути {MODEL} — считаю только по энергии")

    # --- таблица ---
    print("\n" + "=" * 92)
    print("ДОЛЯ НЕЙРОНОВ FFN, НЕОБХОДИМАЯ ДЛЯ ДОЛИ ЭНЕРГИИ (реальный корпус)")
    print("=" * 92)
    print(f"{'слой':<8}{'80%':>9}{'90%':>9}{'95%':>9}{'99%':>9}"
          f"{'блоков@90%':>12}{'блоков@95%':>12}{'мертвых':>10}")
    print("-" * 92)
    for li in layers:
        c = per_layer_energy[li]
        print(f"blk.{li:<4}{c['frac_neurons_for_80'] * 100:>8.1f}%"
              f"{c['frac_neurons_for_90'] * 100:>8.1f}%"
              f"{c['frac_neurons_for_95'] * 100:>8.1f}%"
              f"{c['frac_neurons_for_99'] * 100:>8.1f}%"
              f"{c['frac_blocks32_for_90'] * 100:>11.1f}%"
              f"{c['frac_blocks32_for_95'] * 100:>11.1f}%"
              f"{c['dead']:>10}")

    def agg(d: dict[int, dict]) -> dict:
        if not d:
            return {}
        return {k: round(float(np.mean([v[k] for v in d.values()])), 4)
                for k in next(iter(d.values()))}

    mean_energy = agg(per_layer_energy)
    mean_imp = agg(per_layer_importance)

    print("-" * 92)
    print(f"СРЕДНЕЕ по энергии:  90% -> {mean_energy['frac_neurons_for_90'] * 100:.1f}% нейронов, "
          f"95% -> {mean_energy['frac_neurons_for_95'] * 100:.1f}%, "
          f"блоками32 90% -> {mean_energy['frac_blocks32_for_90'] * 100:.1f}%")
    if mean_imp:
        print(f"СРЕДНЕЕ по важности: 90% -> {mean_imp['frac_neurons_for_90'] * 100:.1f}% нейронов, "
              f"95% -> {mean_imp['frac_neurons_for_95'] * 100:.1f}%, "
              f"блоками32 90% -> {mean_imp['frac_blocks32_for_90'] * 100:.1f}%")

    prev = ROOT / "bench" / "results" / "activation_sparsity_qwen38.json"
    if prev.exists():
        old = json.loads(prev.read_text(encoding="utf-8"))
        o = old.get("overall", {})
        print(f"\nдля сравнения, старый (битый) профиль: 90% -> "
              f"{o.get('mean_neurons_for_90pct_energy')} ; 95% -> "
              f"{o.get('mean_neurons_for_95pct_energy')}")

    print("\n" + "=" * 92)
    print("КАК ЧИТАТЬ")
    print("=" * 92)
    print("Если 90% энергии требует ~20% нейронов — статический hot-core живой,")
    print("и прунинг даёт до 5x по байтам CPU-яруса (ценой PPL, гейт обязателен).")
    print("Если ~60-80% — идея закрыта: экономия меньше цены качества.")
    print("Разница между 'по энергии' и 'по важности' показывает, насколько старая")
    print("метрика льстила: активация без нормы столбца завышает роль шумных нейронов.")
    print("=" * 92)

    if args.json:
        print(json.dumps({
            "imatrix": str(IMATRIX), "calib_tokens": n_tok,
            "per_layer_energy": {str(k): v for k, v in per_layer_energy.items()},
            "per_layer_importance": {str(k): v for k, v in per_layer_importance.items()},
            "mean_energy": mean_energy, "mean_importance": mean_imp,
        }, ensure_ascii=False, indent=2))
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps({
            "imatrix": str(IMATRIX), "calib_tokens": n_tok,
            "per_layer_energy": {str(k): v for k, v in per_layer_energy.items()},
            "per_layer_importance": {str(k): v for k, v in per_layer_importance.items()},
            "mean_energy": mean_energy, "mean_importance": mean_imp,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nсохранено: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

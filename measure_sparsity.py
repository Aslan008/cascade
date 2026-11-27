"""Measure SwiGLU activation sparsity using Q8_0 model (trivial dequantization)."""
import numpy as np
import gguf
import sys

GGUF_PATH = "D:/LLM Models/Qwen3.5-0.8B-Q8_0.gguf"

print(f"=== Reading GGUF: {GGUF_PATH} ===", flush=True)
reader = gguf.GGUFReader(GGUF_PATH)

arch = bytes(reader.get_field("general.architecture").parts[-1]).decode()
hidden_size = int(reader.get_field(f"{arch}.embedding_length").parts[-1][0])
intermediate_size = int(reader.get_field(f"{arch}.feed_forward_length").parts[-1][0])
num_layers = int(reader.get_field(f"{arch}.block_count").parts[-1][0])
full_attn_interval = 4
fai = reader.get_field(f"{arch}.full_attention_interval")
if fai is not None:
    full_attn_interval = int(fai.parts[-1][0])

print(f"Arch: {arch}, Hidden: {hidden_size}, Inter: {intermediate_size}, Layers: {num_layers}, AttnInterval: {full_attn_interval}", flush=True)

tensors = {}
for t in reader.tensors:
    tensors[t.name] = t

def dequantize_q8_0(tensor):
    """Q8_0: block=32, fp16 scale + 32 int8. 34 bytes per block."""
    data = np.frombuffer(tensor.data.tobytes(), dtype=np.uint8)
    rows, cols = int(tensor.shape[0]), int(tensor.shape[1]) if len(tensor.shape) > 1 else 1
    n_blocks = rows * cols // 32
    result = np.zeros(rows * cols, dtype=np.float32)
    for b in range(n_blocks):
        off = b * 34
        scale = np.frombuffer(data[off:off+2], dtype=np.float16)[0].astype(np.float32)
        qs = np.frombuffer(data[off+2:off+34], dtype=np.int8).astype(np.float32)
        result[b*32:(b+1)*32] = scale * qs
    return result.reshape(rows, cols)

def dequantize_f32(tensor):
    rows, cols = int(tensor.shape[0]), int(tensor.shape[1]) if len(tensor.shape) > 1 else 1
    return np.frombuffer(tensor.data.tobytes(), dtype=np.float32).reshape(rows, cols).copy()

def dequantize_tensor(tensor):
    ttype = tensor.tensor_type
    if ttype == 0:
        return dequantize_f32(tensor)
    elif ttype == 8:
        return dequantize_q8_0(tensor)
    else:
        raise ValueError(f"Unsupported type {ttype}")

# Load FFN weights for first N layers
N_LAYERS = min(8, num_layers)
print(f"\n=== Dequantizing FFN weights for {N_LAYERS} layers ===", flush=True)

gate_w, up_w, down_w, post_norms = {}, {}, {}, {}

for i in range(N_LAYERS):
    for suffix, target in [("ffn_gate", gate_w), ("ffn_up", up_w), ("ffn_down", down_w)]:
        name = f"blk.{i}.{suffix}.weight"
        if name in tensors:
            target[i] = dequantize_tensor(tensors[name])
    pn = f"blk.{i}.post_attention_norm.weight"
    if pn in tensors:
        post_norms[i] = dequantize_tensor(tensors[pn])
    print(f"  L{i}: gate={gate_w.get(i, None).shape if i in gate_w else 'N/A'}", flush=True)

# Load token embeddings
token_embd = None
if "token_embd.weight" in tensors:
    token_embd = dequantize_tensor(tensors["token_embd.weight"])
    print(f"  token_embd: {token_embd.shape}", flush=True)

# Helpers
def rms_norm(x, weight, eps=1e-6):
    variance = np.mean(x ** 2, axis=-1, keepdims=True)
    return (x / np.sqrt(variance + eps)) * weight.flatten()

def silu(x):
    return x / (1.0 + np.exp(-x))

# Generate inputs
np.random.seed(42)
input_seqs = [
    np.random.randint(0, 1000, size=128),
    np.random.randint(0, 5000, size=128),
    np.random.randint(0, 2000, size=128),
    np.random.randint(0, 3000, size=256),
    np.random.randint(0, 10000, size=64),
]

if token_embd is not None:
    print("\n=== Using token embeddings ===", flush=True)
    emb_t = token_embd.T  # (vocab, hidden)
    hidden_inputs = [emb_t[seq] for seq in input_seqs]
else:
    hidden_inputs = [np.random.randn(s, hidden_size).astype(np.float32) * 0.5
                     for s in [128, 128, 128, 256, 64]]

# Measure sparsity
print("\n=== Measuring SwiGLU activation sparsity ===", flush=True)

thresholds = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
all_results = {t: [] for t in thresholds}
per_layer = {}
rel_results = {0.01: [], 0.05: [], 0.1: [], 0.2: []}
top_k = {}

for seq_idx, hidden in enumerate(hidden_inputs):
    print(f"\n  Seq {seq_idx+1}: {hidden.shape[0]} tokens", flush=True)
    x = hidden.astype(np.float32)

    for li in range(N_LAYERS):
        if li not in gate_w or li not in up_w:
            continue

        xn = rms_norm(x, post_norms[li]) if li in post_norms else x

        gate_out = xn @ gate_w[li]
        up_out = xn @ up_w[li]
        activation = silu(gate_out) * up_out

        act_abs = np.abs(activation).flatten()
        max_act = act_abs.max()
        mean_act = act_abs.mean()

        if li not in per_layer:
            per_layer[li] = {t: [] for t in thresholds}
            per_layer[li]['max'] = []
            per_layer[li]['mean'] = []

        per_layer[li]['max'].append(max_act)
        per_layer[li]['mean'].append(mean_act)

        for th in thresholds:
            af = np.mean(act_abs > th)
            all_results[th].append(af)
            per_layer[li][th].append(af)

        if seq_idx == 0:
            print(f"    L{li}: max={max_act:.4f}, mean={mean_act:.4f}, "
                  f"active(>0.1)={all_results[0.1][-1]:.1%}", flush=True)

        # Relative threshold
        act2d = np.abs(activation)
        max_pp = act2d.max(axis=-1, keepdims=True)
        max_pp = np.maximum(max_pp, 1e-8)
        for th in [0.01, 0.05, 0.1, 0.2]:
            rel_results[th].append(np.mean(act2d > th * max_pp))

        # Top-k for 99% energy
        if li not in top_k:
            top_k[li] = []
        n_sample = min(20, activation.shape[0])
        for pos in np.random.choice(activation.shape[0], n_sample, replace=False):
            sa = np.sort(np.abs(activation[pos]))[::-1]
            cs = np.cumsum(sa)
            tot = cs[-1]
            if tot > 0:
                k = np.searchsorted(cs / tot, 0.99) + 1
                top_k[li].append(k / intermediate_size)

        # Propagate through down + residual
        if li in down_w:
            x = x + activation @ down_w[li]

# Summary
print("\n" + "=" * 60, flush=True)
print("=== SPARSITY SUMMARY ===", flush=True)
print("=" * 60, flush=True)
print(f"Model: Qwen3.5-0.8B (Q8_0)", flush=True)
print(f"Arch: {arch}, Hidden: {hidden_size}, Inter: {intermediate_size}", flush=True)
print(f"Layers: {num_layers} (measured {N_LAYERS}), Attn interval: {full_attn_interval}", flush=True)
print()

print("--- Absolute threshold ---", flush=True)
for th in thresholds:
    f = all_results[th]
    if f:
        m, s = np.mean(f)*100, np.std(f)*100
        print(f"  |act| > {th:>5.2f}:  active={m:5.1f}% +/- {s:4.1f}%  ->  sparse={100-m:.1f}%", flush=True)

print("\n--- Per-layer active fraction (threshold=0.1) ---", flush=True)
for i in sorted(per_layer.keys()):
    f = per_layer[i][0.1]
    lt = "ATTN" if i % full_attn_interval == 0 else "SSM"
    print(f"  L{i:2d} ({lt}): active={np.mean(f)*100:5.1f}%  "
          f"max={np.mean(per_layer[i]['max']):.3f}  mean={np.mean(per_layer[i]['mean']):.4f}", flush=True)

print("\n--- Relative threshold (fraction of per-token max) ---", flush=True)
for th in [0.01, 0.05, 0.1, 0.2]:
    f = rel_results[th]
    if f:
        print(f"  > {th*100:>4.0f}% of max:  active={np.mean(f)*100:5.1f}%  ->  sparse={100-np.mean(f)*100:.1f}%", flush=True)

print("\n--- Top-k: fraction of neurons for 99% energy ---", flush=True)
for i in sorted(top_k.keys()):
    f = top_k[i]
    if f:
        lt = "ATTN" if i % full_attn_interval == 0 else "SSM"
        print(f"  L{i:2d} ({lt}): top-k(99%) = {np.mean(f)*100:.1f}% "
              f"(min={np.min(f)*100:.1f}%, max={np.max(f)*100:.1f}%)", flush=True)

# Interpretation
print("\n" + "=" * 60, flush=True)
print("=== INTERPRETATION ===", flush=True)
print("=" * 60, flush=True)

primary = np.mean(all_results[0.1]) * 100
rel_primary = np.mean(rel_results[0.1]) * 100
tk_mean = np.mean([np.mean(v) for v in top_k.values() if v]) * 100

print(f"\nPrimary (|act| > 0.1): {primary:.1f}% active -> {100-primary:.1f}% could be skipped", flush=True)
print(f"Relative (>10% of max): {rel_primary:.1f}% active", flush=True)
print(f"Top-k for 99% energy: {tk_mean:.1f}% of neurons needed", flush=True)
print()

if primary < 20:
    print("SPARSE: <20% active -> RankPage/sparse FFN is VIABLE", flush=True)
elif primary < 40:
    print("MODERATE: 20-40% active -> marginal for RankPage", flush=True)
else:
    print("DENSE: >40% active -> sparse FFN approach NOT viable", flush=True)

print(f"\nNOTE: 0.8B model. Larger models (27B) tend to be MORE sparse.", flush=True)
print(f"NOTE: Input is embeddings without attention/SSM processing.", flush=True)
print(f"      Real hidden states may show different sparsity patterns.", flush=True)
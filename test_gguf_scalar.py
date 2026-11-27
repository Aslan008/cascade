"""Quick test: read GGUF scalar fields correctly."""
import gguf
import numpy as np

r = gguf.GGUFReader("D:/LLM Models/Qwen3.5-0.8B.Q4_K_M.gguf")

# Test get_field on scalar fields
for name in ["general.architecture", "qwen35.embedding_length", "qwen35.feed_forward_length", "qwen35.block_count", "qwen35.full_attention_interval"]:
    f = r.get_field(name)
    if f is None:
        print(f"  {name}: NOT FOUND")
        continue
    print(f"  {name}: types={f.types}, parts_count={len(f.parts)}")
    for idx, p in enumerate(f.parts):
        print(f"    part[{idx}]: dtype={p.dtype}, shape={p.shape}, val={p}")
    # Try gguf_scalar_to_np
    try:
        v = r.gguf_scalar_to_np(f)
        print(f"    gguf_scalar_to_np: {v} (type={type(v)})")
    except Exception as e:
        print(f"    gguf_scalar_to_np error: {e}")
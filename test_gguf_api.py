"""Quick test: explore GGUFReader API."""
import gguf
r = gguf.GGUFReader("D:/LLM Models/Qwen3.5-0.8B.Q4_K_M.gguf")
print("GGUFReader methods:", [m for m in dir(r) if not m.startswith('_')])
print()
print("Fields:")
for name, field in r.fields.items():
    val = r.get_field(name) if hasattr(r, 'get_field') else None
    if val is not None:
        parts = val.parts
        print(f"  {name}: type={field.types}, parts_count={len(parts)}")
    else:
        print(f"  {name}: type={field.types}")
    if name in ["general.architecture", "qwen3.embedding_length", "qwen3.feed_forward_length", "qwen3.block_count"]:
        # Try to read value
        for attr in ['value', 'data', 'contents']:
            if hasattr(field, attr):
                v = getattr(field, attr)
                print(f"    .{attr} = {v}")
print()
print("First 10 tensors:")
for t in r.tensors[:10]:
    print(f"  {t.name}: shape={t.shape}, type={t.tensor_type}")
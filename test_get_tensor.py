"""Test gguf get_tensor with integer index, and test raw tensor data."""
import gguf
import numpy as np

r = gguf.GGUFReader("D:/LLM Models/Qwen3.5-0.8B.Q4_K_M.gguf")

# Find tensor index
for idx, t in enumerate(r.tensors):
    if t.name == "blk.0.ffn_gate.weight":
        print(f"Found at index {idx}: {t.name}, type={t.tensor_type}, shape={list(t.shape)}")
        
        # Try get_tensor with integer
        result = r.get_tensor(idx)
        print(f"get_tensor({idx}) type: {type(result)}")
        print(f"  name: {result.name}")
        print(f"  shape: {list(result.shape)}")
        print(f"  tensor_type: {result.tensor_type}")
        print(f"  data type: {type(result.data)}")
        print(f"  data len: {len(result.data)}")
        print(f"  first 16 bytes: {list(result.data[:16])}")
        
        # Check if data is raw quantized bytes or dequantized floats
        raw = result.data
        print(f"  raw dtype: {raw.dtype}")
        print(f"  raw bytes: {raw.nbytes}")
        
        # Try interpreting as float32
        try:
            f32 = np.frombuffer(raw, dtype=np.float32)
            print(f"  as f32: first 5 = {f32[:5]}, has_nan={np.any(np.isnan(f32))}")
        except:
            pass
        
        # Try interpreting as float16
        try:
            f16 = np.frombuffer(raw, dtype=np.float16)
            print(f"  as f16: first 5 = {f16[:5]}")
        except:
            pass
        
        break

# Also check Q8_0 tensor (output_norm is F32, token_embd is Q6_K)
print("\n--- Check other tensor types ---")
for idx, t in enumerate(r.tensors):
    if t.name in ["output_norm.weight", "token_embd.weight", "blk.0.attn_qkv.weight"]:
        print(f"  {t.name}: type={t.tensor_type}, shape={list(t.shape)}, data_len={len(t.data)}, data_dtype={t.data.dtype}")
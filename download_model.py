"""Download Qwen3-0.6B from HuggingFace for sparsity measurement."""
import sys
print("Starting download...", flush=True)
try:
    from huggingface_hub import snapshot_download
    path = snapshot_download(
        "Qwen/Qwen3-0.6B",
        allow_patterns=["*.json", "*.safetensors", "tokenizer*", "vocab*", "merges*"],
    )
    print(f"Downloaded to: {path}", flush=True)
except Exception as e:
    print(f"Error: {e}", flush=True)
    sys.exit(1)
# Kaskad / Llama-server launcher for Nanbeige 4.2 3B (64k context, optimized for Argent)
# Requirements: llama.cpp >= b10159 (supports 'nanbeige' architecture with num_loops=2)

$LLAMA_DIR = "C:\llama"
$MODEL_PATH = "D:\LLM Models\Nanbeige4.2-3B-Q8_0.gguf"
$PORT = 8080
$CTX = 128000

# VRAM Budget (RTX 4060 Laptop 8GB):
# - Weights (Q8_0): ~4.13 GiB
# - KV Cache (44 logical layers @ 65536 tokens, Q4_0): ~3.09 GiB
# - Compute & Flash Attention buffer: ~0.35 GiB
# Total: ~7.57 GiB (fits within 8GB VRAM with -ngl 99 or -ngl 20 for safety)

Write-Host "Starting Nanbeige 4.2-3B for Argent on port $PORT with ctx=$CTX..." -ForegroundColor Cyan

& "$LLAMA_DIR\llama-server.exe" `
  -m "$MODEL_PATH" `
  -ngl 99 `
  -c $CTX `
  -fa on `
  -ctk q4_0 `
  -ctv q8_0 `
  -np 1 `
  -t 12 `
  --host 127.0.0.1 `
  --port $PORT `
  --reasoning on `
  --context-shift


# Kaskad / Llama-server launcher for Ternary-Bonsai-27B (Q2_g64, optimized for Argent & OpenAI API)
# Model: D:\LLM Models\Ternary-Bonsai-27B-Q2_g64.gguf (7.59 GB)
# GPU: RTX 4060 Laptop 8GB VRAM

$LLAMA_DIR = "C:\llama"
$MODEL_PATH = "D:\LLM Models\Ternary-Bonsai-27B-Q2_g64.gguf"
$PORT = 8080
$CTX = 65536

# VRAM Budget notes (RTX 4060 Laptop 8GB):
# - Weights (Q2_g64): ~7.05 GiB
# - KV Cache (q4_0 / q8_0, 16 full-attention layers @ 8192 ctx): ~0.38 GiB
# - Compute buffer (Flash Attention): ~0.25 GiB
# Total: ~7.68 GiB (Fits entirely within 8GB VRAM when GPU is free!)
# NOTE: If other GPU apps (e.g. Ollama) are running, stop them first to free VRAM.

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " Starting Ternary-Bonsai-27B on port $PORT with ctx=$CTX" -ForegroundColor Cyan
Write-Host " OpenAI API endpoint: http://127.0.0.1:$PORT/v1" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

& "$LLAMA_DIR\llama-server.exe" `
  -m "$MODEL_PATH" `
  -ngl 99 `
  -c $CTX `
  -fa on `
  -ctk q4_0 `
  -ctv q4_0 `
  -np 1 `
  -t 12 `
  --temp 0.7 `
  --top-p 0.95 `
  --top-k 20 `
  --host 127.0.0.1 `
  --port $PORT `
  --reasoning-budget 0 `
  --reasoning-format deepseek

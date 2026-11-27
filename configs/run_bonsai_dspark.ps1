# Kaskad / Llama-server launcher for Ternary-Bonsai-27B WITH DFlash Speculative Decoding
# Main model: D:\LLM Models\Ternary-Bonsai-27B-Q2_g64.gguf (7.59 GB, ~7.05 GiB weights on GPU)
# Draft model: D:\LLM Models\Ternary-Bonsai-27B-dflash-Q4_1.gguf (0.98 GB, runs on CPU threads)
# Target: 100% GPU VRAM for main model, 0 MB VRAM overhead for draft

$LLAMA_DIR = "C:\llama"
$MAIN_MODEL = "D:\LLM Models\Ternary-Bonsai-27B-Q2_g64.gguf"
$DRAFT_MODEL = "D:\LLM Models\Ternary-Bonsai-27B-dflash-Q4_1.gguf"
$PORT = 8080
$CTX = 32768

# Architecture Notes:
# - Main model (27B Q2_0 upstream group-64): 100% in RTX 4060 Laptop (8188 MiB VRAM)
# - Draft model (DFlash Q4_1 6-layer): runs on Intel Core i7-13650HX CPU threads (--spec-draft-ngl 0)
# - Speculative speedup: ~23.4 tok/s (vs ~10-12 tok/s non-speculative, >2x speedup!)

Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host " Starting Ternary-Bonsai-27B + DFlash Speculative Decoding" -ForegroundColor Cyan
Write-Host " Port: $PORT | Context: $CTX | Draft n_max: 3" -ForegroundColor Cyan
Write-Host " Speed: ~23.4 tok/s (>2x faster than non-speculative decode)" -ForegroundColor Green
Write-Host "=================================================================" -ForegroundColor Cyan

& "$LLAMA_DIR\llama-server.exe" `
  -m "$MAIN_MODEL" `
  -ngl 99 `
  --spec-draft-model "$DRAFT_MODEL" `
  --spec-draft-ngl 0 `
  --spec-type draft-dflash `
  --spec-draft-n-max 3 `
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

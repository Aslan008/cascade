# Kaskad / Llama-server launcher for Bonsai-Turbo (Q2_K FFN, 51 GPU layers)
# Main model: D:\kaskad-turbo\Ternary-Bonsai-27B-turbo-q2_k.gguf (7.67 GB, hybrid Q2_0 GPU + Q2_K CPU)
# Speed: ~16.7 tok/s clean decode (faster than Qwen3.8 MTP!)
# Optimized for: Argent, OpenAI API on RTX 4060 Laptop (8GB VRAM)

param(
    [int]$Port = 8080,
    [int]$Ctx = 32768
)

$LLAMA_DIR = "C:\llama"
$MAIN_MODEL = "D:\kaskad-turbo\Ternary-Bonsai-27B-turbo-q2_k.gguf"
$TEMPLATE = Join-Path $PSScriptRoot "qwen_chat_template.jinja"

# Optimized Tensor Placement:
# - Blocks 13..63 FFN (51 layers) + ALL Attention + ALL SSM (Mamba) -> GPU VRAM (~5.3 GiB)
# - Blocks 0..12 FFN (13 layers) in AVX-VNNI Q2_K -> CPU RAM (~0.9 GiB)
# - KV Cache (q4_0 @ 32k) -> GPU VRAM (~2.25 GiB)
# Total GPU VRAM footprint: ~7.56 GiB / 8.18 GiB (optimal performance without swapping!)
$OT_PATTERN = "blk\.([0-9]|1[0-2])\.ffn_(up|gate|down)=CPU"

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host " Starting Ternary-Bonsai-27B Turbo (51 GPU layers, Q2_K AVX-VNNI)" -ForegroundColor Cyan
Write-Host " Port: $Port | Context: $Ctx | Speed: ~16.7 tok/s" -ForegroundColor Green
Write-Host " OpenAI API endpoint: http://127.0.0.1:$Port/v1" -ForegroundColor Yellow
Write-Host "==================================================================" -ForegroundColor Cyan

& "$LLAMA_DIR\llama-server.exe" `
  -m "$MAIN_MODEL" `
  -ngl 99 `
  -ot "$OT_PATTERN" `
  -c $Ctx `
  -fa on `
  -ctk q4_0 `
  -ctv q4_0 `
  -np 1 `
  -t 12 `
  --chat-template-file "$TEMPLATE" `
  --temp 0.7 `
  --top-p 0.95 `
  --top-k 20 `
  --host 127.0.0.1 `
  --port $Port `
  --reasoning-budget 0 `
  --reasoning-format deepseek

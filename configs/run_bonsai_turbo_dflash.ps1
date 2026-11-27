# Kaskad / Llama-server launcher for Bonsai-Turbo (Q2_K FFN) + DFlash Speculative Decoding
# Main model: D:\kaskad-turbo\Ternary-Bonsai-27B-turbo-q2_k.gguf (7.67 GB, hybrid Q2_0 GPU + Q2_K CPU)
# Draft model: D:\LLM Models\Ternary-Bonsai-27B-dflash-Q4_1.gguf (0.91 GB, DFlash 6-layer on GPU/CPU)
# Optimized for: Argent, OpenAI API, and maximum decode speed on RTX 4060 Laptop (8GB VRAM)

param(
    [int]$Port = 8080,
    [int]$Ctx = 32768,
    [int]$DraftNMax = 3,
    [int]$DraftNgl = 99
)

$LLAMA_DIR = "C:\llama"
$MAIN_MODEL = "D:\kaskad-turbo\Ternary-Bonsai-27B-turbo-q2_k.gguf"
$DRAFT_MODEL = "D:\LLM Models\Ternary-Bonsai-27B-dflash-Q4_1.gguf"
$TEMPLATE = Join-Path $PSScriptRoot "qwen_chat_template.jinja"

# Tensor Split:
# - Blocks 27..63 FFN (37 layers) + ALL Attention + ALL SSM (Mamba) -> GPU VRAM (~4.95 GiB)
# - Blocks 0..26 FFN (27 layers) in AVX-VNNI Q2_K -> CPU RAM (~1.9 GiB)
# - Draft DFlash model (0.91 GiB) -> GPU VRAM
# - KV Cache (q4_0 @ 32k) -> GPU VRAM (~2.25 GiB)
# Total GPU VRAM footprint: ~7.6 GiB (safely fits in 8.18 GiB VRAM without PCIe swapping!)
$OT_PATTERN = "blk\.([0-9]|1[0-9]|2[0-6])\.ffn_(up|gate|down)=CPU"

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host " Starting Ternary-Bonsai-27B Turbo (Q2_K) + DFlash Speculative" -ForegroundColor Cyan
Write-Host " Port: $Port | Context: $Ctx | Draft n_max: $DraftNMax" -ForegroundColor Cyan
Write-Host " Features: Prefix Cache (Jinja) | Q2_K AVX-VNNI | DFlash Decoder" -ForegroundColor Green
Write-Host " OpenAI API endpoint: http://127.0.0.1:$Port/v1" -ForegroundColor Yellow
Write-Host "==================================================================" -ForegroundColor Cyan

& "$LLAMA_DIR\llama-server.exe" `
  -m "$MAIN_MODEL" `
  -ngl 99 `
  -ot "$OT_PATTERN" `
  --spec-draft-model "$DRAFT_MODEL" `
  --spec-type draft-dflash `
  --spec-draft-n-max $DraftNMax `
  --spec-draft-ngl $DraftNgl `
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

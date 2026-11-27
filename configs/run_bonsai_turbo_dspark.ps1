# Kaskad / Llama-server launcher for Ternary-Bonsai-27B Turbo (Prism Fork)
# Main model: D:\LLM Models\Ternary-Bonsai-27B-Q2_g64.gguf (7.06 GB, 100% in VRAM, 64/64 layers on RTX 4060)
# Draft model: D:\kaskad-turbo\Ternary-Bonsai-27B-dspark-compact.gguf (824 MB in RAM on 12 CPU cores)
# Measured Speed: ~35.4 tok/s decode | ~85% acceptance | TTFT < 0.4s
# VRAM footprint: ~7.34 GiB / 8.18 GiB (0 PCIe swapping, zero VRAM contention)
# Optimized for: Argent, Web UI, OpenAI API

param(
    [int]$Port = 8080,
    [int]$Ctx = 8192,
    [string]$CacheTypeK = "tbq3",
    [string]$CacheTypeV = "tbq3",
    [int]$DraftNMax = 2,
    [string]$DraftVariant = "selective",  # "selective" (642 MB, max peak speed) or "compact" (824 MB)
    [int]$DraftThreads = 14,
    [int]$ReasoningBudget = 0,
    [switch]$SurgeSpec,                   # Enable experimental SurgeSpec pipelined ahead phantom drafting
    [switch]$NoAdaptiveWindow             # Disable Adaptive dynamic draft window
)

$LLAMA_DIR = Join-Path $PSScriptRoot "..\llama.cpp\build\bin\Release"
$MAIN_MODEL = "D:\LLM Models\Ternary-Bonsai-27B-Q2_g64.gguf"

if ($DraftVariant -eq "selective") {
    $DRAFT_MODEL = "D:\kaskad-turbo\Ternary-Bonsai-27B-dspark-selective.gguf"
} else {
    $DRAFT_MODEL = "D:\kaskad-turbo\Ternary-Bonsai-27B-dspark-compact.gguf"
}

$TEMPLATE = Join-Path $PSScriptRoot "qwen_chat_template.jinja"

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host " Starting Ternary-Bonsai-27B Turbo (DSpark Selective Speculation)" -ForegroundColor Cyan
Write-Host " Model: $MAIN_MODEL (100% GPU VRAM)" -ForegroundColor Cyan
Write-Host " Drafter: $DraftVariant ($DRAFT_MODEL on $DraftThreads CPU cores)" -ForegroundColor Cyan
Write-Host " Port: $Port | Context: $Ctx | Draft n_max: $DraftNMax" -ForegroundColor Cyan
Write-Host " Technology: TurboQuant TBQ3 KV Cache (3.125-bit) + DSpark" -ForegroundColor Green
Write-Host " VRAM footprint: ~7.7 GiB / 8.18 GiB @ 16k ctx (0 PCIe swapping)" -ForegroundColor Green
Write-Host " OpenAI API endpoint: http://127.0.0.1:$Port/v1" -ForegroundColor Yellow
Write-Host "==================================================================" -ForegroundColor Cyan

$extraArgs = @()
if ($SurgeSpec) {
    $extraArgs += "--spec-surge"
}
if (-not $NoAdaptiveWindow) {
    $extraArgs += "--spec-adaptive"
}

& "$LLAMA_DIR\llama-server.exe" `
  -m "$MAIN_MODEL" `
  -ngl 99 `
  --spec-draft-model "$DRAFT_MODEL" `
  --spec-type draft-dspark `
  --spec-draft-n-max $DraftNMax `
  --spec-draft-ngl 0 `
  --spec-draft-threads $DraftThreads `
  --spec-draft-threads-batch $DraftThreads `
  -c $Ctx `
  -fa on `
  -ctk $CacheTypeK `
  -ctv $CacheTypeV `
  -np 1 `
  -t 6 `
  --poll 100 `
  --chat-template-file "$TEMPLATE" `
  --temp 0.7 `
  --top-p 0.95 `
  --top-k 20 `
  --host 127.0.0.1 `
  --port $Port `
  --cache-prompt `
  --cache-reuse 64 `
  -sps 0.0 `
  --reasoning-budget $ReasoningBudget `
  --reasoning-format deepseek `
  @extraArgs


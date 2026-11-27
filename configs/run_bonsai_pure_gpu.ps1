# Kaskad / Llama-server launcher for Ternary-Bonsai-27B Pure GPU (Prism Fork)
# Main model: D:\LLM Models\Ternary-Bonsai-27B-Q2_g64.gguf (7.06 GB, 100% on RTX 4060 GPU)
# Zero CPU offloading | Zero Draft latency | Native Ternary CUDA Kernels
# Measured Speed: ~28.3 tok/s decode | ~51.5 tok/s prompt eval | TTFT < 0.5s
# VRAM footprint: ~7.34 GiB / 8.18 GiB

param(
    [int]$Port = 8080,
    [int]$Ctx = 4096,
    [int]$ReasoningBudget = 0
)

$LLAMA_DIR = Join-Path $PSScriptRoot "..\llama.cpp\build\bin\Release"
$MAIN_MODEL = "D:\LLM Models\Ternary-Bonsai-27B-Q2_g64.gguf"
$TEMPLATE = Join-Path $PSScriptRoot "qwen_chat_template.jinja"

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host " Starting Ternary-Bonsai-27B Pure GPU (100% VRAM Execution)" -ForegroundColor Cyan
Write-Host " Port: $Port | Context: $Ctx | Layers: 64/64 on RTX 4060" -ForegroundColor Cyan
Write-Host " Speed: ~28.3 tok/s | TTFT: <0.5s | VRAM: ~7.34 GiB / 8.18 GiB" -ForegroundColor Green
Write-Host " OpenAI API endpoint: http://127.0.0.1:$Port/v1" -ForegroundColor Yellow
Write-Host "==================================================================" -ForegroundColor Cyan

& "$LLAMA_DIR\llama-server.exe" `
  -m "$MAIN_MODEL" `
  -ngl 99 `
  -c $Ctx `
  -fa on `
  -ctk q4_0 `
  -ctv q4_0 `
  -np 1 `
  -t 6 `
  --poll 100 `
  --chat-template-file "$TEMPLATE" `
  --temp 0.7 `
  --top-p 0.95 `
  --top-k 20 `
  --host 127.0.0.1 `
  --port $Port `
  --reasoning-budget $ReasoningBudget `
  --reasoning-format deepseek

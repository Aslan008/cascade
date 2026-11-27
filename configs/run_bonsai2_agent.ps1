# Kaskad / Llama-server launcher for Ternary-Bonsai-2-27B-PQ2_0 (Agent / Coding Configuration)
# Model: D:\LLM Models\Ternary-Bonsai-2-27B-PQ2_0_patched.gguf (7.21 GB, 100% in VRAM, 64/64 layers on RTX 4060)
# Zero CPU offloading | Zero PCIe swapping | Native Ternary WGMMA CUDA Kernels
# Measured Speed: ~29.4 tok/s decode | ~185 tok/s prompt eval | TTFT < 0.2s
# VRAM footprint: ~7.11 GiB / 8.18 GiB @ 8k ctx | ~7.55 GiB @ 32k ctx (TBQ3 / Q4_0 KV cache)
# Optimized for: Autonomous AI Agents (Argent, Claude Code, Cline, Aider, OpenAI API)

param(
    [int]$Port = 8080,
    [int]$Ctx = 65536,
    [string]$CacheTypeK = "tbq3_0",
    [string]$CacheTypeV = "tbq3_0",
    [float]$Temp = 0.2,
    [float]$TopP = 0.9,
    [int]$TopK = 20,
    [int]$ReasoningBudget = -1,  # -1 for unlimited thinking in reasoning_content; 0 to disable thinking for instant tool calls
    [string]$ReasoningFormat = "deepseek"
)

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $ScriptDir) { $ScriptDir = $PSScriptRoot }
if (-not $ScriptDir) { $ScriptDir = "C:\Users\mshat\Desktop\cascade\configs" }

$LLAMA_DIR = Join-Path $ScriptDir "..\llama.cpp\build\bin\Release"
$MAIN_MODEL = "D:\LLM Models\Ternary-Bonsai-2-27B-PQ2_0_patched.gguf"
$TEMPLATE = Join-Path $ScriptDir "qwen_chat_template.jinja"

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host " Starting Ternary-Bonsai-2-27B-PQ2_0 Agent Server (Prism Fork)" -ForegroundColor Cyan
Write-Host " Model: $MAIN_MODEL (100% GPU VRAM, 64/64 layers)" -ForegroundColor Cyan
Write-Host " Port: $Port | Context: $Ctx | KV: $CacheTypeK / $CacheTypeV" -ForegroundColor Cyan
Write-Host " Temp: $Temp | Top-P: $TopP | Reasoning: $ReasoningFormat (budget: $ReasoningBudget)" -ForegroundColor Cyan
Write-Host " Speed: ~29.4 tok/s | KV cache reuse: ON | Host: 127.0.0.1:$Port" -ForegroundColor Green
Write-Host " OpenAI API endpoint: http://127.0.0.1:$Port/v1" -ForegroundColor Yellow
Write-Host "==================================================================" -ForegroundColor Cyan

$extraArgs = @()
if ($ReasoningBudget -ge 0) {
    $extraArgs += @("--reasoning-budget", "$ReasoningBudget")
}

& "$LLAMA_DIR\llama-server.exe" `
    -m "$MAIN_MODEL" `
    -ngl 99 `
    -c $Ctx `
    -fa on `
    -ctk $CacheTypeK `
    -ctv $CacheTypeV `
    -np 1 `
    -t 6 `
    --poll 100 `
    --cache-prompt `
    --cache-reuse 64 `
    -sps 0.0 `
    --chat-template-file "$TEMPLATE" `
    --temp $Temp `
    --top-p $TopP `
    --top-k $TopK `
    --host 127.0.0.1 `
    --port $Port `
    --reasoning-format $ReasoningFormat `
    @extraArgs

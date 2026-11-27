# ==============================================================================
# TERNARY-BONSAI-2.5-27B + ELASTIC CONTEXT BRIDGE (Port 8085 -> Port 8080)
# ==============================================================================
# Hardware: RTX 4060 Laptop (8GB VRAM) + Core i7-13650HX
# Model   : Ternary-Bonsai-2.5-27B-PQ2_0-mtp_patched.gguf (64/64 layers in VRAM)
# Speed   : ~28.9 t/s decode | ~95.3 t/s prompt eval (Pure GPU, TBQ3_0 KV cache)
# Bridge  : Elastic Context Bridge on port 8085 (100% KV-Cache Prefix Reuse,
#           Context Safeguard, Multimodal Sanitizer, Anti-Loop, Physics-CDCL)
# ==============================================================================

param(
    [int]$Ctx = 32768,
    [int]$ServerPort = 8080,
    [int]$BridgePort = 8085,
    [string]$CacheTypeK = "tbq3_0",
    [string]$CacheTypeV = "tbq3_0",
    [float]$Temp = 0.2,
    [float]$TopP = 0.9,
    [int]$TopK = 20,
    [int]$SlidingWindow = 0,
    [switch]$AutoBudget,
    [switch]$EnableSymbolic,
    [switch]$NoBrowser
)

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $ScriptDir) { $ScriptDir = $PSScriptRoot }
if (-not $ScriptDir) { $ScriptDir = "C:\Users\mshat\Desktop\cascade\configs" }

$llamaBin = Join-Path $ScriptDir "..\llama.cpp\build\bin\Release"
if (-not (Test-Path "$llamaBin\llama-server.exe")) {
    $llamaBin = "C:\llama"
}

$modelPath = "D:\LLM Models\Ternary-Bonsai-2.5-27B-PQ2_0-mtp_patched.gguf"
if (-not (Test-Path $modelPath)) {
    $modelPath = "D:\LLM Models\Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf"
}
if (-not (Test-Path $modelPath)) {
    Write-Host "[ERROR] Модель не найдена по пути: $modelPath" -ForegroundColor Red
    exit 1
}

$templatePath = Join-Path $ScriptDir "qwen_chat_template.jinja"
$bridgeScript = Join-Path $ScriptDir "elastic_bridge.py"
if (-not (Test-Path $bridgeScript)) {
    Write-Host "[ERROR] Не найден скрипт моста: $bridgeScript" -ForegroundColor Red
    exit 1
}

Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host "   TERNARY-BONSAI-2.5-27B + ELASTIC CONTEXT BRIDGE (PORT $BridgePort)  " -ForegroundColor Green
Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host "  Model   : $(Split-Path -Leaf $modelPath) (64/64 layers in VRAM)" -ForegroundColor Gray
Write-Host "  Context : $Ctx tokens (Flash Attention, KV: $CacheTypeK/$CacheTypeV)" -ForegroundColor Gray
Write-Host "  Backend : llama-server on http://127.0.0.1:$ServerPort" -ForegroundColor Gray
Write-Host "  Bridge  : http://127.0.0.1:$BridgePort (OpenAI API: /v1)" -ForegroundColor Yellow
Write-Host "=================================================================`n" -ForegroundColor Cyan

function Clean-Port([int]$p) {
    try {
        $netstat = netstat -ano | Select-String ":$p\s+.*LISTENING"
        if ($netstat) {
            foreach ($line in $netstat) {
                $parts = ($line -split '\s+') | Where-Object { $_ -ne "" }
                $pidVal = $parts[-1]
                if ($pidVal -and $pidVal -match '^\d+$' -and [int]$pidVal -ne $PID) {
                    Write-Host "[Clean] Завершение старого процесса на порту $p (PID $pidVal)..." -ForegroundColor Yellow
                    Stop-Process -Id ([int]$pidVal) -Force -ErrorAction SilentlyContinue
                }
            }
        }
    }
    catch {
        # ignore
    }
}

Clean-Port $ServerPort
Clean-Port $BridgePort
Start-Sleep -Milliseconds 400

# 1. Запуск llama-server
Write-Host "[1/3] Запуск ядра llama-server (100% GPU Offload)..." -ForegroundColor Cyan

$serverArgs = @(
    "-m", "`"$modelPath`"",
    "-ngl", "99",
    "-fa", "on",
    "-c", "$Ctx",
    "-ctk", "$CacheTypeK",
    "-ctv", "$CacheTypeV",
    "-np", "1",
    "-t", "6",
    "--poll", "100",
    "--cache-prompt",
    "--cache-reuse", "64",
    "-sps", "0.0",
    "--chat-template-file", "`"$templatePath`"",
    "--host", "127.0.0.1",
    "--port", "$ServerPort",
    "--reasoning-format", "deepseek",
    "--temp", "$Temp",
    "--top-p", "$TopP",
    "--top-k", "$TopK"
)

$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = "$llamaBin\llama-server.exe"
$psi.Arguments = $serverArgs -join " "
$psi.UseShellExecute = $false
$psi.CreateNoWindow = $false

$serverProc = [System.Diagnostics.Process]::Start($psi)

try {
    $serverProc.PriorityClass = [System.Diagnostics.ProcessPriorityClass]::High
}
catch {
    # ignore
}

Write-Host "Ожидание инициализации весов в VRAM..." -ForegroundColor Gray
$ready = $false
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Seconds 1
    if ($serverProc.HasExited) { break }
    if (Test-NetConnection -ComputerName 127.0.0.1 -Port $ServerPort -InformationLevel Quiet -WarningAction SilentlyContinue) {
        $ready = $true
        break
    }
}

if (-not $ready) {
    Write-Host "[ОШИБКА] llama-server не ответил за 60 секунд." -ForegroundColor Red
    if ($serverProc -and -not $serverProc.HasExited) { $serverProc.Kill() }
    exit 1
}

Write-Host "[OK] Ядро запущено на порту $ServerPort (~28.9 ток/сек)" -ForegroundColor Green

# 2. Прогрев CUDA-графа
Write-Host "[2/3] Экспресс-прогрев CUDA..." -ForegroundColor Gray
try {
    $warmBody = '{"prompt":"Hi","n_predict":1}'
    $warmBytes = [System.Text.Encoding]::UTF8.GetBytes($warmBody)
    $wReq = [System.Net.HttpWebRequest]::Create("http://127.0.0.1:$ServerPort/completion")
    $wReq.Method = "POST"
    $wReq.ContentType = "application/json"
    $wReq.ContentLength = $warmBytes.Length
    $wReq.Timeout = 5000
    $wStream = $wReq.GetRequestStream()
    $wStream.Write($warmBytes, 0, $warmBytes.Length)
    $wStream.Close()
    $wResp = $wReq.GetResponse()
    $wResp.Close()
    Write-Host "[OK] CUDA-ядро прогрето." -ForegroundColor Green
}
catch {
    # warmup non-fatal
}

# 3. Запуск Elastic Context Bridge и открытие WebUI
$uiUrl = "http://127.0.0.1:$BridgePort"
Write-Host "[3/3] Запуск Elastic Context Bridge на $uiUrl -> 127.0.0.1:$ServerPort" -ForegroundColor Cyan

if (-not $NoBrowser) {
    Start-Job -ScriptBlock {
        param($url)
        Start-Sleep -Seconds 2
        Start-Process $url
    } -ArgumentList $uiUrl | Out-Null
}

Write-Host "`n=================================================================" -ForegroundColor Green
Write-Host "  МОСТ ГОТОВ: http://127.0.0.1:$BridgePort (OpenAI API: /v1)    " -ForegroundColor White -BackgroundColor DarkGreen
Write-Host "  Для остановки нажми Ctrl+C в этом окне                         " -ForegroundColor DarkGray
Write-Host "=================================================================`n" -ForegroundColor Green

$bridgeArgs = @(
    $bridgeScript,
    "--host", "127.0.0.1",
    "--port", "$BridgePort",
    "--target-url", "http://127.0.0.1:$ServerPort",
    "--sliding-window", "$SlidingWindow",
    "--max-ctx", "$Ctx"
)
if (-not $AutoBudget) {
    $bridgeArgs += "--no-auto-budget"
}
if ($EnableSymbolic) {
    $bridgeArgs += "--enable-symbolic"
}

try {
    & python @bridgeArgs
}
finally {
    Write-Host "`nОстановка сервисов..." -ForegroundColor Yellow
    if ($serverProc -and -not $serverProc.HasExited) {
        Write-Host "Завершение llama-server..." -ForegroundColor Gray
        $serverProc.Kill()
    }
    Write-Host "Все процессы чисто остановлены." -ForegroundColor Green
}

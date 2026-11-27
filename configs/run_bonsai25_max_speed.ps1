# ==============================================================================
# TERNARY-BONSAI-2.5-27B MAX-SPEED ENGINE (Pure GPU VRAM Saturated Decoding)
# ==============================================================================
# Hardware: RTX 4060 Laptop (8GB VRAM) + Core i7-13650HX
# Model   : Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf (6.98 GiB, 64/64 layers on GPU)
# VRAM    : 100% Offload (~7.31 GiB / 8.00 GiB @ 32k ctx with TBQ3_0 KV cache)
# Speed   : ~28.9 t/s decode | ~95.3 t/s prompt eval (0 CPU offload)
# Note    : --spec-type draft-mtp не включается, т.к. в текущей сборке llama.cpp
#           падает на Hadamard-таблице token_embd.weight в blk.64.
# Mode    : Direct Standalone llama-server (Direct Port 8080)
# ==============================================================================

param(
    [int]$Ctx = 32768,
    [int]$Port = 8080,
    [string]$CacheTypeK = "tbq3_0",
    [string]$CacheTypeV = "tbq3_0",
    [float]$Temp = 0.2,
    [float]$TopP = 0.9,
    [int]$TopK = 20,
    [int]$ReasoningBudget = -1,
    [string]$ReasoningFormat = "deepseek",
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
if (-not (Test-Path $templatePath)) {
    Write-Host "[ERROR] Шаблон чата не найден: $templatePath" -ForegroundColor Red
    exit 1
}

Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host "   TERNARY-BONSAI-2.5-27B MAX SPEED ENGINE (DIRECT STANDALONE)  " -ForegroundColor Green
Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host "  Model   : Ternary-Bonsai-2.5-27B-PQ2_0 (64/64 layers in VRAM)" -ForegroundColor Gray
Write-Host "  GPU     : NVIDIA GeForce RTX 4060 Laptop (8GB VRAM, Native WGMMA)" -ForegroundColor Gray
Write-Host "  Context : $Ctx tokens (Flash Attention, KV Quant: $CacheTypeK/$CacheTypeV)" -ForegroundColor Gray
Write-Host "  Mode    : Direct llama-server on port $Port (Pure GPU, 0 CPU offload)" -ForegroundColor Yellow
Write-Host "=================================================================`n" -ForegroundColor Cyan

# 0. Очистка зависшего процесса на порту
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

Clean-Port $Port
Start-Sleep -Milliseconds 500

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
    "--port", "$Port",
    "--reasoning-format", "$ReasoningFormat",
    "--temp", "$Temp",
    "--top-p", "$TopP",
    "--top-k", "$TopK"
)

if ($ReasoningBudget -ge 0) {
    $serverArgs += @("--reasoning-budget", "$ReasoningBudget")
}

$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = "$llamaBin\llama-server.exe"
$psi.Arguments = $serverArgs -join " "
$psi.UseShellExecute = $false
$psi.CreateNoWindow = $false

$serverProc = [System.Diagnostics.Process]::Start($psi)

# Приоритет реального времени для процесса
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
    if ($serverProc.HasExited) {
        break
    }
    if (Test-NetConnection -ComputerName 127.0.0.1 -Port $Port -InformationLevel Quiet -WarningAction SilentlyContinue) {
        $ready = $true
        break
    }
}

if (-not $ready) {
    Write-Host "[ОШИБКА] llama-server не ответил за 60 секунд." -ForegroundColor Red
    if ($serverProc -and -not $serverProc.HasExited) { $serverProc.Kill() }
    exit 1
}

Write-Host "[OK] Ядро успешно запущено! Пропускная способность: ~28.9 ток/сек" -ForegroundColor Green

# 2. Прогрев CUDA-графа 1 тестовым токеном для мгновенного первого отклика
Write-Host "[2/3] Экспресс-прогрев CUDA..." -ForegroundColor Gray
try {
    $warmBody = '{"prompt":"Hi","n_predict":1}'
    $warmBytes = [System.Text.Encoding]::UTF8.GetBytes($warmBody)
    $wReq = [System.Net.HttpWebRequest]::Create("http://127.0.0.1:$Port/completion")
    $wReq.Method = "POST"
    $wReq.ContentType = "application/json"
    $wReq.ContentLength = $warmBytes.Length
    $wReq.Timeout = 5000
    $wStream = $wReq.GetRequestStream()
    $wStream.Write($warmBytes, 0, $warmBytes.Length)
    $wStream.Close()
    $wResp = $wReq.GetResponse()
    $wResp.Close()
    Write-Host "[OK] CUDA-ядро прогрето и зафиксировано в VRAM." -ForegroundColor Green
}
catch {
    # warmup non-fatal
}

# 3. Открытие интерфейса в браузере и удержание процесса
$uiUrl = "http://127.0.0.1:$Port"
Write-Host "[3/3] Прямой доступ на порту $Port & открытие $uiUrl" -ForegroundColor Cyan

if (-not $NoBrowser) {
    Start-Job -ScriptBlock {
        param($url)
        Start-Sleep -Seconds 2
        Start-Process $url
    } -ArgumentList $uiUrl | Out-Null
}

Write-Host "`n=================================================================" -ForegroundColor Green
Write-Host "  СЕРВЕР ГОТОВ: http://127.0.0.1:$Port (OpenAI API: /v1)          " -ForegroundColor White -BackgroundColor DarkGreen
Write-Host "  Для остановки нажми Ctrl+C в этом окне                         " -ForegroundColor DarkGray
Write-Host "=================================================================`n" -ForegroundColor Green

try {
    while (-not $serverProc.HasExited) {
        Start-Sleep -Milliseconds 300
    }
}
finally {
    Write-Host "`nОстановка сервисов..." -ForegroundColor Yellow
    if ($serverProc -and -not $serverProc.HasExited) {
        Write-Host "Завершение llama-server..." -ForegroundColor Gray
        $serverProc.Kill()
    }
    Write-Host "Все процессы чисто остановлены." -ForegroundColor Green
}

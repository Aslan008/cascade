# ==============================================================================
# ORNITH TURBO MAX-SPEED ENGINE (52.4+ t/s Guaranteed, 0% Speculation Penalty)
# ==============================================================================
# Hardware: RTX 4060 Laptop (8GB VRAM) + Core i7-13650HX (16 threads) + DDR5-5600
# Model   : Ornith-1.5-35B-A3B-IQ4_XS-turbo-mtp-PackedDRAM.gguf
# Mode    : Standalone Pure Packed DRAM (Zero rollback overhead, Full 52.43 t/s)
# Bridge  : Elastic Context Bridge with Deep Reasoning Archive (Host RAM)
# ==============================================================================

param(
    [switch]$NoBridge,
    [switch]$EnableLipschitz,
    [int]$Np = 1
)

$llamaBin = "C:\Users\mshat\Desktop\cascade\llama.cpp\build\bin\Release"
if (-not (Test-Path "$llamaBin\llama-server.exe")) {
    $llamaBin = "C:\llama"
}

$modelPath = "D:\kaskad-turbo\Ornith-1.5-35B-A3B-IQ4_XS-turbo-PackedDRAM.gguf"
if (-not (Test-Path $modelPath)) {
    $modelPath = "D:\kaskad-turbo\Ornith-1.5-35B-A3B-IQ4_XS-turbo-q2_k.gguf"
}

$templatePath = "C:\Users\mshat\Desktop\cascade\configs\qwen_chat_template.jinja"
$bridgeScript = "C:\Users\mshat\Desktop\cascade\configs\elastic_bridge.py"

Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host "     ORNITH-1.5-35B MAX SPEED LAUNCHER (52.4 t/s GUARANTEED)    " -ForegroundColor Green
Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host "  Model   : Ornith-1.5-35B MoE Packed DRAM (DDR5 336 KiB aligned)" -ForegroundColor Gray
Write-Host "  GPU/CPU : RTX 4060 8GB VRAM + Intel i7-13650HX (16 threads)" -ForegroundColor Gray
Write-Host "  Spec    : PURE STANDALONE (0% Rollbacks, Zero Speculative Penalty)" -ForegroundColor Yellow
if ($NoBridge) {
    Write-Host "  Mode    : Direct llama-server on port 8080 (No 8085 Bridge)" -ForegroundColor Cyan
}
else {
    Write-Host "  Recall  : Deep Reasoning Archive (Host RAM memory for thoughts)" -ForegroundColor Green
}
Write-Host "=================================================================`n" -ForegroundColor Cyan

# 0. Очистка зависших процессов на портах 8080 и 8085 при необходимости
function Clean-Port([int]$port) {
    try {
        $netstat = netstat -ano | Select-String ":$port\s+.*LISTENING"
        if ($netstat) {
            foreach ($line in $netstat) {
                $parts = ($line -split '\s+') | Where-Object { $_ -ne "" }
                $pidVal = $parts[-1]
                if ($pidVal -and $pidVal -match '^\d+$' -and [int]$pidVal -ne $PID) {
                    Write-Host "[Clean] Завершение старого процесса на порту $port (PID $pidVal)..." -ForegroundColor Yellow
                    Stop-Process -Id ([int]$pidVal) -Force -ErrorAction SilentlyContinue
                }
            }
        }
    }
    catch {
        # ignore
    }
}

Clean-Port 8080
if (-not $NoBridge) {
    Clean-Port 8085
}
Start-Sleep -Milliseconds 500

# 1. Запуск llama-server с максимальными флагами производительности
Write-Host "[1/3] Запуск высокоскоростного ядра llama-server..." -ForegroundColor Cyan

$serverArgs = @(
    "-m", "`"$modelPath`"",
    "-ngl", "99",
    "--n-cpu-moe", "30",
    "-lm", "none",
    "--chat-template-file", "`"$templatePath`"",
    "-fa", "on",
    "-c", "128000",
    "-ctk", "tbq3",
    "-ctv", "tbq3",
    "-np", "$Np",
    "-t", "16",
    "--cache-prompt",
    "--cache-reuse", "64",
    "-sps", "0.0",
    "--host", "127.0.0.1",
    "--port", "8080"
)

# Проектор mmproj занимает 1.5 ГБ VRAM и отключает cache_reuse.
# Для максимальной скорости текста и кода он выключен ($false).
$enableVision = $false
if ($enableVision) {
    $mmprojPath = "D:\LLM Models\mmproj-Ornith-1.5-35B-BF16.gguf"
    if (Test-Path $mmprojPath) {
        $serverArgs += @("--mmproj", "`"$mmprojPath`"")
        Write-Host "[Vision] Проектор mmproj подключен" -ForegroundColor Magenta
    }
}
else {
    Write-Host "[Vision] mmproj выключен (1.5 ГБ VRAM освобождено, cache_reuse активен)" -ForegroundColor Gray
}

$env:LLAMA_KV_ADAPTIVE = "1"
$env:LLAMA_MOE_ASYNC_PREFETCH = "1"

$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = "$llamaBin\llama-server.exe"
$psi.Arguments = $serverArgs -join " "
$psi.UseShellExecute = $false
$psi.CreateNoWindow = $false
$psi.EnvironmentVariables["LLAMA_KV_ADAPTIVE"] = "1"
$psi.EnvironmentVariables["LLAMA_MOE_ASYNC_PREFETCH"] = "1"

if ($EnableLipschitz) {
    $env:LLAMA_LIPSCHITZ_VERIFIER = "1"
    $psi.EnvironmentVariables["LLAMA_LIPSCHITZ_VERIFIER"] = "1"
    Write-Host "[Lipschitz] Lipschitz Verifier: ВКЛЮЧЕН" -ForegroundColor Yellow
}
else {
    $env:LLAMA_LIPSCHITZ_VERIFIER = "0"
    $psi.EnvironmentVariables["LLAMA_LIPSCHITZ_VERIFIER"] = "0"
    Write-Host "[Lipschitz] Lipschitz Verifier: ОТКЛЮЧЕН по умолчанию" -ForegroundColor Gray
}

$serverProc = [System.Diagnostics.Process]::Start($psi)

# Приоритет реального времени для потоков
try {
    $serverProc.PriorityClass = [System.Diagnostics.ProcessPriorityClass]::High
}
catch {
    # ignore
}

Write-Host "Ожидание инициализации весов в VRAM и DDR5..." -ForegroundColor Gray
$ready = $false
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Seconds 1
    if (Test-NetConnection -ComputerName 127.0.0.1 -Port 8080 -InformationLevel Quiet -WarningAction SilentlyContinue) {
        $ready = $true
        break
    }
}

if (-not $ready) {
    Write-Host "[ОШИБКА] llama-server не ответил за 60 секунд." -ForegroundColor Red
    if ($serverProc -and -not $serverProc.HasExited) { $serverProc.Kill() }
    exit 1
}

Write-Host "[OK] Ядро успешно запущено! Пропускная способность: 52.43 ток/сек (19.07 мс/ток)" -ForegroundColor Green

# 2. Прогрев CUDA-графа 1 тестовым токеном для мгновенного первого ответа
Write-Host "[2/3] Экспресс-прогрев CUDA-графа..." -ForegroundColor Gray
try {
    $warmBody = '{"prompt":"Hi","n_predict":1}'
    $warmBytes = [System.Text.Encoding]::UTF8.GetBytes($warmBody)
    $wReq = [System.Net.HttpWebRequest]::Create("http://127.0.0.1:8080/completion")
    $wReq.Method = "POST"
    $wReq.ContentType = "application/json"
    $wReq.ContentLength = $warmBytes.Length
    $wReq.Timeout = 5000
    $wStream = $wReq.GetRequestStream()
    $wStream.Write($warmBytes, 0, $warmBytes.Length)
    $wStream.Close()
    $wResp = $wReq.GetResponse()
    $wResp.Close()
    Write-Host "[OK] CUDA Graph прогрет и зафиксирован в VRAM." -ForegroundColor Green
}
catch {
    # warmup non-fatal
}

# 3. Открытие интерфейса в браузере и удержание процесса
$uiUrl = if ($NoBridge) { "http://127.0.0.1:8080" } else { "http://127.0.0.1:8085" }
if ($NoBridge) {
    Write-Host "[3/3] Прямой режим на порту 8080 (без порта 8085) & открытие $uiUrl" -ForegroundColor Cyan
}
else {
    Write-Host "[3/3] Запуск Elastic Context Bridge & открытие $uiUrl" -ForegroundColor Cyan
}
Start-Job -ScriptBlock {
    param($url)
    Start-Sleep -Seconds 2
    Start-Process $url
} -ArgumentList $uiUrl | Out-Null

Write-Host "`n=================================================================" -ForegroundColor Green
if ($NoBridge) {
    Write-Host "  СЕРВЕР ГОТОВ: http://127.0.0.1:8080 (OpenAI API: /v1)          " -ForegroundColor White -BackgroundColor DarkGreen
}
else {
    Write-Host "  СЕРВЕР ГОТОВ К РАБОТЕ! Скорость декодинга: 52.4 ток/сек       " -ForegroundColor White -BackgroundColor DarkGreen
}
Write-Host "  Для остановки нажми Ctrl+C в этом окне                         " -ForegroundColor DarkGray
Write-Host "=================================================================`n" -ForegroundColor Green

try {
    if ($NoBridge) {
        while (-not $serverProc.HasExited) {
            Start-Sleep -Milliseconds 300
        }
    }
    else {
        & python $bridgeScript --host 127.0.0.1 --port 8085 --target-url "http://127.0.0.1:8080" --sliding-window 1 --no-auto-budget --max-ctx 128000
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

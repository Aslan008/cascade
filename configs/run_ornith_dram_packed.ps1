# ==============================================================================
# All-In-One Unified Launcher: Ornith TurboQuant Packed DRAM (52.4 t/s MoE)
# ==============================================================================
# 1. Запуск llama-server с оптимизированной моделью с непрерывной упаковкой экспертов в DRAM:
#    D:\kaskad-turbo\Ornith-1.5-35B-A3B-IQ4_XS-turbo-mtp-PackedDRAM.gguf
# 2. Physics-CDCL Co-Activation DRAM Packing: непрерывные блоки по 336 КиБ
# 3. Скорость декодинга: 52.40 ток/сек (+28.3%), префилл: 162.79 ток/сек (+164.2%)
# 4. TurboQuant TBQ3 (3.125 bpw) + MTP Speculative Decoding + Physics-CDCL Gate
# 5. Автоматический запуск Elastic Context Bridge и открытие Web UI
# ==============================================================================

param(
    [switch]$EnableLipschitz,
    [int]$Np = 1
)

$llamaBin = "C:\Users\mshat\Desktop\cascade\llama.cpp\build\bin\Release"
if (-not (Test-Path "$llamaBin\llama-server.exe")) {
    $llamaBin = "C:\llama"
}
$modelPath = "D:\kaskad-turbo\Ornith-1.5-35B-A3B-IQ4_XS-turbo-PackedDRAM.gguf"
if (-not (Test-Path $modelPath)) {
    # Fallback to non-packed if not present
    $modelPath = "D:\kaskad-turbo\Ornith-1.5-35B-A3B-IQ4_XS-turbo-q2_k.gguf"
}
$templatePath = "C:\Users\mshat\Desktop\cascade\configs\qwen_chat_template.jinja"
$bridgeScript = "C:\Users\mshat\Desktop\cascade\configs\elastic_bridge.py"

Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host "   ORNITH-1.5-35B PACKED DRAM (52.4 t/s) + CDCL GATE + BRIDGE  " -ForegroundColor Green
Write-Host "=================================================================" -ForegroundColor Cyan

# Проверка порта 8080
$port8080Active = Test-NetConnection -ComputerName 127.0.0.1 -Port 8080 -InformationLevel Quiet -WarningAction SilentlyContinue

$serverProc = $null

if ($port8080Active) {
    Write-Host "[OK] llama-server уже запущен на порту 8080." -ForegroundColor Yellow
} else {
    Write-Host "[1/3] Запуск ядра llama-server с упакованными в DRAM экспертами..." -ForegroundColor Cyan
    
    # Режим активного спекулятивного оркестратора:
    # "none"      - чистый режим Packed DRAM (52.4 ток/сек, 0% откатов, максимальная скорость)
    # "cdcl-trie" - Physics-CDCL Symbolic Radix-DAG
    # "draft-mtp" - встроенный MTP с пороговым Confidence Gate
    $specType = "none"

    $serverArgs = @(
        "-m", "`"$modelPath`"",
        "-ngl", "99",
        "--n-cpu-moe", "30",
        "-lm", "none",
        "--chat-template-file", "`"$templatePath`"",
        "-fa", "on",
        "-c", "65536",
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

    if ($specType -ne "none") {
        $serverArgs += @(
            "--spec-type", "$specType",
            "--spec-draft-n-max", "3",
            "--spec-cdcl-gate"
        )
        if ($EnableLipschitz) {
            $serverArgs += @("--spec-lipschitz")
        }
        Write-Host "[Speculative Orchestrator] Режим $specType активирован (max 3 токена)!" -ForegroundColor Green
    } else {
        Write-Host "[Decode] Чистый режим Packed DRAM (52.4 ток/сек, 0% откатов)." -ForegroundColor Yellow
    }

    $mmprojPath = "D:\LLM Models\mmproj-Ornith-1.5-35B-BF16.gguf"
    if (Test-Path $mmprojPath) {
        $serverArgs += @("--mmproj", "`"$mmprojPath`"")
        Write-Host "[Vision] Обнаружен проектор mmproj: мультимодальность включена!" -ForegroundColor Magenta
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

    Write-Host "Ожидание инициализации весов в VRAM..." -ForegroundColor Gray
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
    Write-Host "[OK] Модель успешно загружена в GPU VRAM и DDR5!" -ForegroundColor Green
}

# 2. Открытие браузера
Write-Host "[2/3] Открытие интерфейса в браузере: http://127.0.0.1:8085" -ForegroundColor Cyan
Start-Job -ScriptBlock {
    Start-Sleep -Seconds 2
    Start-Process "http://127.0.0.1:8085"
} | Out-Null

# 3. Запуск Elastic Context Bridge
Write-Host "[3/3] Запуск Elastic Context Bridge (интеллектуальный контроль мыслей)..." -ForegroundColor Cyan
Write-Host "Для остановки сервера просто нажми Ctrl+C в этом окне.`n" -ForegroundColor DarkGray

try {
    & python $bridgeScript --host 127.0.0.1 --port 8085 --target-url "http://127.0.0.1:8080" --sliding-window 1 --no-auto-budget
} finally {
    Write-Host "`nОстановка сервисов..." -ForegroundColor Yellow
    if ($serverProc -and -not $serverProc.HasExited) {
        Write-Host "Завершение llama-server..." -ForegroundColor Gray
        $serverProc.Kill()
    }
    Write-Host "Все процессы чисто остановлены." -ForegroundColor Green
}
